# Plot annual changes in the CPUE-weighted tuna centroids overlaid on OMZ boundary contours.
import os
from pathlib import Path
import pandas as pd
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.ticker import MultipleLocator
from matplotlib.lines import Line2D
import warnings
import scipy.ndimage as ndimage
import matplotlib.ticker as mticker
warnings.filterwarnings("ignore")
from matplotlib.colors import to_rgb
import matplotlib.colors as mcolors

letter_color = 'black'
no_letters = str(letter_color).lower() in {'none', 'transparent', 'white'}
file_suffix = '_no_letters' if no_letters else ''
text_color = 'none' if str(letter_color).lower() in {'none', 'transparent'} else letter_color

# Remove small isolated regions from OMZ fields.
def remove_small_blobs(da, level, min_size=15):
    """Remove isolated OMZ regions smaller than the minimum cell count."""
    omz_mask = (da <= level).values
    labeled, num_features = ndimage.label(omz_mask)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    too_small_labels = np.where((sizes > 0) & (sizes < min_size))[0]
    remove_mask = np.isin(labeled, too_small_labels)
    return xr.where(remove_mask, level + 10, da)

# Load OMZ fields and calculate the period ensemble means.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig4"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig4"
input_dir = RAW_DATA_DIR / "oxygen" / "OMZ" / "update_1960-2025"
products = ['Jingwei', 'GT-ML', 'UW-ML', 'IAP', 'NCEI', 'GT-OI', "UTAS"]

OMZ_CACHE = PROCESSED_DIR / "OMZ20_ensemble_mean_1980-1989_2016-2025_lat-20_20_lon-130_290.nc"
cache_loaded = False

if OMZ_CACHE.is_file():
    try:
        with xr.open_dataset(OMZ_CACHE) as ds_cache:
            required_vars = {"ens_early", "ens_late"}
            if required_vars.issubset(ds_cache.data_vars):
                ens_early = ds_cache["ens_early"].load()
                ens_late = ds_cache["ens_late"].load()
                cache_loaded = True
                print(f"Loaded OMZ ensemble cache: {OMZ_CACHE}")
            else:
                print(f"OMZ cache is missing required variables; recalculating: {OMZ_CACHE}")
    except Exception as exc:
        print(f"Could not read OMZ cache ({exc}); recalculating from source products.")

if not cache_loaded:
    early_list = []
    late_list = []
    target_grid = None

    print("Calculating the OMZ product ensemble from source data...")
    for prod_name in products:
        file_path = input_dir / f"{prod_name}_OMZ_timeseries.nc"
        if not file_path.is_file():
            continue

        with xr.open_dataset(file_path) as ds:
            time_var = "year" if "year" in ds.coords else "time"
            try:
                if time_var == "year":
                    da_early = ds["o2_min"].sel(year=slice(1980, 1989)).mean(dim="year", skipna=True)
                    da_late = ds["o2_min"].sel(year=slice(2016, 2025)).mean(dim="year", skipna=True)
                else:
                    da_early = ds["o2_min"].sel(time=slice("1980-01-01", "1989-12-31")).mean(dim="time", skipna=True)
                    da_late = ds["o2_min"].sel(time=slice("2016-01-01", "2025-12-31")).mean(dim="time", skipna=True)

                if target_grid is None:
                    target_grid = da_early.load()

                da_early = da_early.interp(lat=target_grid.lat, lon=target_grid.lon, method="nearest")
                da_late = da_late.interp(lat=target_grid.lat, lon=target_grid.lon, method="nearest")
                coords_to_drop = [coord for coord in da_early.coords if coord not in ["lat", "lon"]]
                early_list.append(da_early.drop_vars(coords_to_drop, errors="ignore").load())
                late_list.append(da_late.drop_vars(coords_to_drop, errors="ignore").load())
            except Exception as exc:
                print(f"[{prod_name}] Data processing failed: {exc}. Skipping this product.")

    if not early_list:
        raise RuntimeError(
            "No OMZ cache was available and no source products could be processed. "
            f"Expected source files in: {input_dir}"
        )

    ens_early = xr.concat(early_list, dim="product").mean(dim="product", skipna=True)
    ens_late = xr.concat(late_list, dim="product").mean(dim="product", skipna=True)

    OMZ_CACHE.parent.mkdir(parents=True, exist_ok=True)
    xr.Dataset({"ens_early": ens_early, "ens_late": ens_late}).assign_attrs({
        "variable": "o2_min",
        "early_period": "1980-1989",
        "late_period": "2016-2025",
        "latitude_range": "-20 to 20",
        "longitude_range": "130 to 290",
        "description": "Nearest-neighbor aligned OMZ ensemble mean fields before small-blob cleanup.",
    }).to_netcdf(OMZ_CACHE)
    print(f"Saved OMZ ensemble cache: {OMZ_CACHE}")
ens_early_clean = remove_small_blobs(ens_early, 20, min_size=15)
ens_late_clean  = remove_small_blobs(ens_late,  20, min_size=15)

# Calculate annual CPUE-weighted tuna centroids.
print("Calculating annual tuna CPUE centroids...")
tuna_file = RAW_DATA_DIR / "biology" / "PublicPSTunaSetType.csv"
df = pd.read_csv(tuna_file)

df_eq = df[(df['LatC1'] >= -20) & (df['LatC1'] <= 20) & (df['Year'] >= 1980) & (df['Year'] <= 2025)].copy()

df_eq['Lon360'] = df_eq['LonC1'] % 360

species_markers = {'BET': '^', 'YFT': 'o', 'SKJ': 's'}
species_cog = {}

for sp in species_markers.keys():
    agg_df = df_eq.groupby(['Year', 'LatC1', 'Lon360'])[[sp, 'NumSets']].sum().reset_index()
    agg_df = agg_df[agg_df['NumSets'] > 0]
    agg_df['CPUE'] = agg_df[sp] / agg_df['NumSets']

    def calc_2d_gravity(group):
        """Calculate the CPUE-weighted longitude and latitude for one year."""
        total_cpue = group['CPUE'].sum()
        if total_cpue == 0:
            return pd.Series({'LonG': np.nan, 'LatG': np.nan})
        lon_g = (group['Lon360'] * group['CPUE']).sum() / total_cpue
        lat_g = (group['LatC1'] * group['CPUE']).sum() / total_cpue
        return pd.Series({'LonG': lon_g, 'LatG': lat_g})

    cog_df = agg_df.groupby('Year').apply(calc_2d_gravity).reset_index()
    species_cog[sp] = cog_df

# Calculate centroid longitude shifts between the two periods.
early_years = (1980, 1985)
late_years = (2020, 2024)
km_per_degree_equator = 111.32
shift_rows = []

for sp in species_markers.keys():
    cog = species_cog[sp]
    early_mean_lon = cog.loc[cog['Year'].between(*early_years), 'LonG'].mean()
    late_mean_lon = cog.loc[cog['Year'].between(*late_years), 'LonG'].mean()

    mean_lat = cog.loc[cog['Year'].between(early_years[0], late_years[1]), 'LatG'].mean()
    km_per_degree = km_per_degree_equator * np.cos(np.deg2rad(mean_lat))
    westward_deg = early_mean_lon - late_mean_lon
    westward_km = westward_deg * km_per_degree

    shift_rows.append({
        'species': sp,
        '1980-1985_mean_lon_360': early_mean_lon,
        '2020-2025_mean_lon_360': late_mean_lon,
        'westward_shift_degree': westward_deg,
        'westward_shift_km': westward_km,
        'mean_lat_for_lon_conversion': mean_lat,
    })

shift_df = pd.DataFrame(shift_rows)
print("\nCPUE centroid longitude shift between 1980–1985 and 2020–2025 (positive = westward):")
for _, row in shift_df.iterrows():
    print(
        f"{row['species']}: 1980–1985 mean {row['1980-1985_mean_lon_360']:.3f}°，"
        f"2020–2025 mean {row['2020-2025_mean_lon_360']:.3f}° ; "
        f"westward shift {row['westward_shift_degree']:.3f}°，about {row['westward_shift_km']:.1f} km"
    )


# Plot OMZ boundaries and tuna centroids.
plt.rcParams.update({'font.size': 13})
fig = plt.figure(figsize=(10, 7)) 
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=210))

lon = ens_early.lon.values
lat = ens_early.lat.values

ax.contour(lon, lat, ens_early_clean.values, levels=[20], colors=['royalblue'], 
           linewidths=2.5, linestyles='-', transform=ccrs.PlateCarree(), zorder=4)
ax.contour(lon, lat, ens_late_clean.values, levels=[20], colors=['orangered'], 
           linewidths=2.5, linestyles='-', transform=ccrs.PlateCarree(), zorder=4)

cmap = plt.get_cmap('RdBu_r')
norm = plt.Normalize(1980, 2025)

for sp, marker in species_markers.items():
    df_cog = species_cog[sp].dropna()
    ax.scatter(df_cog['LonG'], df_cog['LatG'], c=df_cog['Year'], cmap=cmap, norm=norm,
                    marker=marker, s=180, edgecolor='black', linewidth=0.8, 
                    transform=ccrs.PlateCarree(), zorder=6, alpha=0.9)

ax.set_extent([229.9, 280, -10.1, 15.1], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=2)
ax.coastlines(resolution='110m', color='black', linewidth=0.8, zorder=3)

gl = ax.gridlines(draw_labels=True, linewidth=0.5, color='gray', alpha=0.5, linestyle='--')
gl.top_labels = False
gl.right_labels = False
gl.ylocator = mticker.FixedLocator([-20, -15, -10, -5, 0, 5, 10, 15, 20])
gl.xlocator = MultipleLocator(15)
gl.xlabel_style = {'size': 20, 'color': text_color}
gl.ylabel_style = {'size': 20, 'color': text_color}

# Place the colorbar in fixed figure coordinates to avoid inset drift on the Cartopy map.
mappable = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
mappable.set_array([])
cax = fig.add_axes([0.525, 0.275, 0.31, 0.028])
cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
cbar.ax.tick_params(labelbottom=True, labelsize=15, pad=2, length=3, labelcolor=text_color)

omz_lines = [
    Line2D([0], [0], color='lightskyblue', lw=1.5, ls='-'),
    Line2D([0], [0], color='royalblue', lw=3.0, ls='-'),
    Line2D([0], [0], color='salmon', lw=1.5, ls='-'),
    Line2D([0], [0], color='orangered', lw=3.0, ls='-')
]

# Save panel a.
save_path = FIGURE_DIR / f"a_regional_Tuna_2D_Gravity_Evolution_long_20{file_suffix}.svg"
os.makedirs(os.path.dirname(save_path), exist_ok=True)
fig.savefig(save_path, dpi=600, format='svg', bbox_inches="tight")
print(f"Panel a saved to: {save_path}")
plt.show() 
