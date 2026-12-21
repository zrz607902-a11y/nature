from pathlib import Path
import warnings
import numpy as np
import xarray as xr
import scipy.ndimage as ndimage
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import cmocean

warnings.filterwarnings("ignore")
letter_color = "black"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams.update({"font.size": 11})
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.major.width"] = 0.8
plt.rcParams["ytick.major.width"] = 0.8
plt.rcParams["hatch.color"] = "#333333"
plt.rcParams["hatch.linewidth"] = 0.5
plt.rcParams["svg.fonttype"] = "none"
# Analysis settings and project paths
early_years = (1980, 1985)
late_years = (2020, 2025)

lat_range = [-20, 20]
lon_range = [130, 290]
plot_depth_range = [0, 1000]

targets_do = [20.0, 60.0]

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig4"
FIGURE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig4"

DO_DATA_DIR = RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025"
OMZ_BOUNDARY_DIR = RAW_DATA_DIR / "oxygen" / "OMZ" / "update_1960-2025" / "-35~35"
WOA23_PATH = RAW_DATA_DIR / "oxygen" / "DO" / "WOA23" / "woa23_all_o00_01.nc"

TREND_CACHE_DIR = PROCESSED_DIR
BOUNDARY_CACHE_DIR = PROCESSED_DIR
for directory in (FIGURE_DIR, TREND_CACHE_DIR, BOUNDARY_CACHE_DIR):
    directory.mkdir(parents=True, exist_ok=True)

products_info = {
    "Jingwei": {"path": DO_DATA_DIR / "Jingwei_o2map_v1.2_WOD25_ShipArgo_with_correction_5500m_sjtu_jingwei.nc", "is_anom": False},
    "GT-ML": {"path": DO_DATA_DIR / "GTML_o2_g1x1z102_NCEI_EN4C14_I24RF_196501-202512.nc", "is_anom": False},
    "UW-ML": {"path": DO_DATA_DIR / "UWML_WOAdepth_gobai-o2-godip-do-v1.2_fixed_time.nc", "is_anom": False},
    "IAP": {"path": DO_DATA_DIR / "IAP_WOAdepth_oxygen_1960_2025.nc", "is_anom": False},
    "NCEI": {"path": DO_DATA_DIR / "NCEI_w25_o_19652025_yearly_anomaly_NCEI.nc", "is_anom": True},
    "UTAS": {"path": DO_DATA_DIR / "UTAS_o_annual_mean_depth_NCEI_Roach_Bindoff_1965_2025.nc", "is_anom": True},
    "GT-OI": {"path": DO_DATA_DIR / "GTOI_o2anom_g1x1z67_NCEI_Ito22_1965-2025.nc", "is_anom": True},
}

lon_common = np.arange(lon_range[0], lon_range[1] + 1, 1.0)
lat_common = np.arange(lat_range[0], lat_range[1] + 1, 1.0)
# OMZ and coordinate helpers
def remove_small_blobs(da, level, min_size=15):
    """Remove small isolated regions from an OMZ field."""
    omz_mask = (da <= level).values
    labeled, _ = ndimage.label(omz_mask)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    too_small_labels = np.where((sizes > 0) & (sizes < min_size))[0]
    remove_mask = np.isin(labeled, too_small_labels)
    return xr.where(remove_mask, level + 10, da)


def adjust_coords(ds):
    """Normalize latitude and longitude coordinate names and order."""
    ds_adj = ds.copy()
    lon_name = "lon" if "lon" in ds_adj.coords else "longitude"
    lat_name = "lat" if "lat" in ds_adj.coords else "latitude"
    ds_adj[lon_name] = ds_adj[lon_name] % 360
    ds_adj = ds_adj.sortby(lon_name)
    ds_adj = ds_adj.sortby(lat_name)
    return ds_adj


def normalize_lat_lon(da):
    """Rename and sort latitude and longitude dimensions."""
    rename_dict = {}

    if "latitude" in da.dims and "lat" not in da.dims:
        rename_dict["latitude"] = "lat"

    if "longitude" in da.dims and "lon" not in da.dims:
        rename_dict["longitude"] = "lon"

    if rename_dict:
        da = da.rename(rename_dict)

    if "lon" in da.coords:
        da = da.assign_coords(lon=da["lon"] % 360).sortby("lon")

    if "lat" in da.coords:
        da = da.sortby("lat")

    return da


def calc_omz_depth(do_da, depth_var, target):
    """Interpolate the shallowest downward crossing of an oxygen threshold."""
    do_diff = do_da - target
    do_diff_shift = do_diff.shift(**{depth_var: -1})
    crossings = (do_diff >= 0) & (do_diff_shift < 0)

    z1 = do_da[depth_var].broadcast_like(do_diff).where(crossings)
    z2 = do_da[depth_var].shift(**{depth_var: -1}).broadcast_like(do_diff).where(crossings)
    s1 = do_diff.where(crossings)
    s2 = do_diff_shift.where(crossings)

    omz_depth = z1 - s1 * (z2 - z1) / (s2 - s1)
    return omz_depth.min(dim=depth_var, skipna=True)


def find_diff_variable(ds):
    """Find the absolute depth-difference variable in a cache."""
    preferred_names = ["diff", "depth_diff", "omz_depth_diff", "depth_change", "absolute_diff", "ens_diff"]

    for variable_name in preferred_names:
        if variable_name in ds.data_vars:
            return variable_name

    candidates = [
        variable_name
        for variable_name in ds.data_vars
        if "diff" in variable_name.lower()
        and "pct" not in variable_name.lower()
        and "percent" not in variable_name.lower()
    ]

    if len(candidates) == 1:
        return candidates[0]

    raise KeyError(
        f"Could not identify an absolute depth-difference variable in {ds.encoding.get('source', 'cache file')}."
        f"Available variables: {list(ds.data_vars)}; candidates: {candidates}"
    )


def select_period_mean(da, time_var, years):
    """Calculate a mean over an inclusive year range."""
    try:
        return da.sel(**{time_var: slice(f"{years[0]}-01-01", f"{years[1]}-12-31")}).mean(dim=time_var, skipna=True)
    except (TypeError, ValueError):
        return da.sel(**{time_var: slice(years[0], years[1])}).mean(dim=time_var, skipna=True)
da_woa_global = None
# Load or calculate the ensemble climatological OMZ boundary.
clim_boundary_cache_file = BOUNDARY_CACHE_DIR / "OMZ_Climatology_Boundary_Ensemble_Cache.nc"

if clim_boundary_cache_file.exists():
    print("Loading cached ensemble climatological OMZ boundary...")

    with xr.open_dataset(clim_boundary_cache_file) as ds_bound:
        ens_clim_o2min = ds_bound["clim_o2min"].load()

else:
    print("Calculating the ensemble climatological OMZ boundary...")

    clim_list = []

    for prod_name in products_info:
        boundary_product_name = prod_name.replace("GT-OI", "GTOI")
        file_path = OMZ_BOUNDARY_DIR / f"{boundary_product_name}_OMZ_timeseries.nc"

        if not file_path.exists():
            file_path = OMZ_BOUNDARY_DIR / f"{prod_name}_OMZ_timeseries.nc"

        if not file_path.exists():
            print(f"Missing OMZ boundary file; skipping {prod_name}.")
            continue

        with xr.open_dataset(file_path) as ds:
            time_var = "year" if "year" in ds.coords else "time"

            if time_var == "year":
                da_clim = ds["o2_min"].sel(year=slice(1980, 2025)).mean(dim="year", skipna=True)
            else:
                da_clim = ds["o2_min"].sel(time=slice("1980-01-01", "2025-12-31")).mean(dim="time", skipna=True)

            da_clim = normalize_lat_lon(da_clim)
            da_clim = da_clim.interp(lat=lat_common, lon=lon_common, method="nearest")
            clim_list.append(da_clim.load())

    if not clim_list:
        raise RuntimeError("No OMZ product files were available to calculate the climatological ensemble boundary.")

    ens_clim_o2min = xr.concat(clim_list, dim="product").mean(dim="product", skipna=True)
    xr.Dataset({"clim_o2min": ens_clim_o2min}).to_netcdf(clim_boundary_cache_file)
# Load cached upper-boundary changes or calculate them from oxygen products.
diff_data_dict = {}

for target_do in targets_do:
    diff_cache_file = TREND_CACHE_DIR / f"OMZ_{target_do}_Ensemble_Trend_Diff_Cache.nc"

    if diff_cache_file.exists():
        print(f"Loading absolute depth-change cache for DO={target_do}: {diff_cache_file}")

        with xr.open_dataset(diff_cache_file) as ds_diff:
            diff_variable = find_diff_variable(ds_diff)
            depth_diff = normalize_lat_lon(ds_diff[diff_variable].squeeze().load())

            if "product" in depth_diff.dims:
                depth_diff = depth_diff.mean(dim="product", skipna=True)

            if "sig" in ds_diff.data_vars:
                sig = normalize_lat_lon(ds_diff["sig"].squeeze().load())
                if "product" in sig.dims:
                    sig = sig.mean(dim="product", skipna=True)
            else:
                sig = xr.ones_like(depth_diff)

        if "lat" not in depth_diff.dims or "lon" not in depth_diff.dims:
            raise ValueError(
                f"{diff_variable} in {diff_cache_file} must have lat/lon dimensions."
                f"Found dimensions: {depth_diff.dims}"
            )

        depth_diff = depth_diff.interp(lat=lat_common, lon=lon_common, method="linear")
        sig = sig.interp(lat=lat_common, lon=lon_common, method="nearest")
        diff_data_dict[target_do] = {"depth_diff": depth_diff, "sig": sig}
        continue

    print(f"No depth-change cache for DO={target_do}; calculating from source data...")

    diff_list = []

    for prod_name, info in products_info.items():
        if not info["path"].exists():
            print(f"Missing oxygen source file; skipping {prod_name}.")
            continue

        with xr.open_dataset(info["path"], use_cftime=True) as ds_raw:
            ds = adjust_coords(ds_raw)

            time_var = "year" if "year" in ds.dims else "time"
            depth_var = next((name for name in ["lev", "depth", "depth_std", "standard_depth"] if name in ds.dims), None)
            lat_var = "lat" if "lat" in ds.dims else "latitude"
            lon_var = "lon" if "lon" in ds.dims else "longitude"

            if depth_var is None:
                raise ValueError(f"Could not identify the depth dimension for {prod_name}; found {list(ds.dims)}")

            ds = ds.sel({
                lon_var: slice(lon_range[0], lon_range[1]),
                lat_var: slice(lat_range[0], lat_range[1]),
                depth_var: slice(plot_depth_range[0], plot_depth_range[1])
            })

            possible_vars = ["o2", "o2anom", "oxygen", "O2", "o_an", "oxy_conc", "o_anom_an"]
            target_var = next((variable_name for variable_name in possible_vars if variable_name in ds.data_vars), list(ds.data_vars)[0])
            da = ds[target_var]

            da_early = select_period_mean(da, time_var, early_years)
            da_late = select_period_mean(da, time_var, late_years)

            if info["is_anom"]:
                if da_woa_global is None:
                    if not WOA23_PATH.is_file():
                        raise FileNotFoundError(
                            "WOA23 climatology is needed only when an anomaly product "
                            f"must be recalculated: {WOA23_PATH}"
                        )
                    with xr.open_dataset(WOA23_PATH, decode_times=False) as ds_woa:
                        ds_woa = adjust_coords(ds_woa)
                        woa_var = "o_an" if "o_an" in ds_woa.data_vars else "o2"
                        woa_mean = (
                            ds_woa[woa_var].mean(dim="time", skipna=True)
                            if "time" in ds_woa[woa_var].dims
                            else ds_woa[woa_var]
                        )
                        da_woa_global = woa_mean.load()
                da_clim = da_woa_global.copy()
                clim_depth = "depth" if "depth" in da_clim.dims else "lev"

                if clim_depth != depth_var:
                    da_clim = da_clim.rename({clim_depth: depth_var})

                clim_interp = da_clim.interp({
                    depth_var: da_early[depth_var],
                    "lat": da_early[lat_var],
                    "lon": da_early[lon_var]
                }, method="nearest").fillna(0)

                da_early = da_early + clim_interp
                da_late = da_late + clim_interp

            depth_e = calc_omz_depth(da_early, depth_var, target_do)
            depth_l = calc_omz_depth(da_late, depth_var, target_do)

            depth_diff = depth_e - depth_l
            depth_diff = normalize_lat_lon(depth_diff)
            diff_regrid = depth_diff.interp(lat=lat_common, lon=lon_common, method="linear")
            diff_list.append(diff_regrid.expand_dims(product=[prod_name]).load())

    if not diff_list:
        raise RuntimeError(f"No products were available to calculate the absolute depth change for DO={target_do}.")

    ens_diff = xr.concat(diff_list, dim="product").mean(dim="product", skipna=True)
    ens_sig = xr.ones_like(ens_diff)

    xr.Dataset({"depth_diff": ens_diff, "sig": ens_sig}).to_netcdf(diff_cache_file)
    diff_data_dict[target_do] = {"depth_diff": ens_diff, "sig": ens_sig}


print("\nPlotting absolute OMZ upper-boundary depth changes...")
# Render the two ensemble depth-change maps.
levels_diff = np.arange(-50, 5, 5)
cmap_base = cmocean.cm.tempo
color_list = [cmap_base(value) for value in np.linspace(0.9, 0.0, len(levels_diff) - 1)]
cmap_custom = mcolors.ListedColormap(color_list)
cmap_custom.set_bad("white")
cmap_custom.set_under(color_list[0])
cmap_custom.set_over(color_list[-1])

def setup_map_axes(ax, title):
    """Format a map panel with geographic ticks and coastlines."""
    ax.set_facecolor("white")
    ax.set_extent([lon_range[0], lon_range[1], lat_range[0], lat_range[1]], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#e0e0e0", edgecolor="none", zorder=2)
    ax.coastlines(resolution="110m", linewidth=0.5, color="black", zorder=3)
    ax.set_xticks(np.arange(lon_range[0], lon_range[1] + 1, 30), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(lat_range[0], lat_range[1] + 1, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=10, length=4, width=0.8, direction="out", labelcolor=letter_color)

fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(12, 6.5), subplot_kw={"projection": ccrs.PlateCarree(central_longitude=210)})
plt.subplots_adjust(right=0.88, hspace=0.35)

lon_mesh, lat_mesh = np.meshgrid(lon_common, lat_common)
letters = ["a", "b"]
cf_out = None

for i, target_do in enumerate(targets_do):
    ax = axes[i]
    ax.set_rasterization_zorder(0)

    diff_da = diff_data_dict[target_do]["depth_diff"]
    sig_da = diff_data_dict[target_do]["sig"]
    diff_plot = np.ma.masked_invalid(diff_da.values)

    cf = ax.contourf(lon_mesh, lat_mesh, diff_plot, cmap=cmap_custom, levels=levels_diff, extend="both", transform=ccrs.PlateCarree(), zorder=-2)
    if cf_out is None:
        cf_out = cf

    sig_mask = np.where(np.ma.getmaskarray(diff_plot), np.nan, (sig_da.values == 1).astype(int))
    ax.contourf(lon_mesh, lat_mesh, sig_mask, levels=[0.5, 1.5], colors="none", hatches=["."], transform=ccrs.PlateCarree(), zorder=-1)

    def contour(target, color, linewidths, linestyle, alpha=0.3):
        ens_clim_clean = remove_small_blobs(ens_clim_o2min, level=target, min_size=15)
        ens_clim_clean = ens_clim_clean.where((ens_clim_clean.lon >= 130) & (ens_clim_clean.lon <= 275))
        cs = ax.contour(lon_common, lat_common, ens_clim_clean.values, levels=[target], colors=color, linewidths=linewidths, linestyles=linestyle, alpha=alpha, transform=ccrs.PlateCarree(), zorder=4)
        ax.clabel(cs, inline=True, fontsize=9, fmt="%d", colors=color, zorder=5)

    if i == 0:
        contour(20, "black", 1.0, "-", alpha=0.8)
        for bg_target in [40.0, 60.0, 80.0, 100.0]:
            contour(bg_target, "black", 1.0, "--", alpha=0.7)
    else:
        contour(60, "black", 1.0, "-", alpha=0.8)
        for bg_target in [80.0, 100.0]:
            contour(bg_target, "black", 1.0, "--", alpha=0.7)

    setup_map_axes(ax, f"{letters[i]} | Ensemble Mean OMZ{int(target_do)} Depth Change (m)")

cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
cbar = fig.colorbar(cf_out, cax=cbar_ax, orientation="vertical", spacing="proportional")
cbar.set_label("OMZ Upper Depth Change (m)", fontsize=12, fontweight="bold", labelpad=10, color=letter_color)
cbar.set_ticks(levels_diff)
cbar.ax.tick_params(labelsize=11, length=4, width=0.8, labelcolor=letter_color)
cbar.outline.set_linewidth(0.8)

save_path = FIGURE_DIR / "OMZ_Comprehensive_Absolute_Depth_Diff_Ensemble_noletters.svg"
fig.savefig(save_path, format="svg", dpi=600, bbox_inches="tight")
plt.show()
print(f"Figure saved: {save_path}")