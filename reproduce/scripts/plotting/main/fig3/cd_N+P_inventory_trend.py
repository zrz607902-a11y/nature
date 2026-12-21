"""Calculate and plot trends in 0–500 m nitrate or phosphate inventory."""
import os
from pathlib import Path
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pymannkendall as mk
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from pyproj import Geod
import warnings

warnings.filterwarnings("ignore")

plt.rcParams['hatch.color'] = 'black'   
plt.rcParams['hatch.linewidth'] = 0.5   
plt.rcParams['svg.fonttype'] = 'path'

# Analysis settings.
letter_color = 'black'
no_letters = str(letter_color).lower() in {'none', 'transparent', 'white'}
file_suffix = '_no_letters' if no_letters else ''
text_color = 'none' if str(letter_color).lower() in {'none', 'transparent'} else letter_color
plt.rcParams.update({'text.color': text_color, 'axes.labelcolor': text_color, 'axes.titlecolor': text_color})

start_year, end_year = 1980, 2023 
depth_range = [0, 500]

target_lat_range = [-20, 20]
target_lon_range = [130, 290]
region_str = f"lat{target_lat_range[0]}to{target_lat_range[1]}_lon{target_lon_range[0]}to{target_lon_range[1]}"

# Input and output paths.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig3"
INVENTORY_DIR = PROCESSED_DIR
cache_dir = PROCESSED_DIR
save_dir = PROJECT_ROOT / "figures" / "main" / "fig3"

data_path = RAW_DATA_DIR / "biology" / "Jingwei_Nutrients_1965_2023_0-2000m.nc"
INVENTORY_DIR.mkdir(parents=True, exist_ok=True)
cache_dir.mkdir(parents=True, exist_ok=True)
save_dir.mkdir(parents=True, exist_ok=True)

def run_inventory_analysis(PLOT_VAR):
    """Calculate and plot the inventory trend for nitrate or phosphate."""
    if PLOT_VAR == "N":
        nc_var_name = "nitrate"
        var_title = "Nitrate"
    elif PLOT_VAR == "P":
        nc_var_name = "phosphate"
        var_title = "Phosphate"
    else:
        raise ValueError(f"Unsupported nutrient: {PLOT_VAR}")

    inventory_file = INVENTORY_DIR / f"{PLOT_VAR}_True_Inventory_0_500m_{region_str}.nc"
    cache_file = cache_dir / f"{PLOT_VAR}_Inventory_Trend_{start_year}_{end_year}_{region_str}.nc"

    print(f"\n" + "="*60)
    print(f"🚀 Starting {var_title} inventory trend analysis (0-500 m).")
    print("="*60 + "\n")

    # Coordinate, trend, and grid-area helpers.
    def adjust_coords(ds):
        """Normalize longitude and latitude coordinate names and ordering."""
        ds_adj = ds.copy()
        lon_name = next((l for l in ['lon', 'longitude'] if l in ds.coords), 'lon')
        lat_name = next((l for l in ['lat', 'latitude'] if l in ds.coords), 'lat')
        ds_adj[lon_name] = ds_adj[lon_name] % 360
        return ds_adj.sortby(lon_name).sortby(lat_name)

    def get_mk_wrapper(time_numeric):
        """Create a Mann-Kendall trend function for grid-cell series."""
        def mk_wrapper(x):
            """Calculate the linear slope and Mann-Kendall significance."""
            valid_idx = ~np.isnan(x)
            if valid_idx.sum() < 10:  
                return np.nan, np.nan
            try:
                x_valid, y_valid = x[valid_idx], time_numeric[valid_idx]
                res = mk.original_test(x_valid)
                slope = np.polyfit(y_valid, x_valid, 1)[0]
                sig = 1 if res.p < 0.05 else 0
                return slope, sig
            except:
                return np.nan, np.nan
        return mk_wrapper

    def calculate_grid_areas(lat_vals, lon_vals):
        """Calculate geodesic areas for grid cells on a latitude-longitude grid."""
        geod = Geod(ellps='WGS84')
        n_lat = len(lat_vals)
        n_lon = len(lon_vals)
        areas = np.zeros((n_lat, n_lon))
        
        # Define grid-cell boundaries.
        dlat = np.abs(lat_vals[1] - lat_vals[0]) if n_lat > 1 else 1.0
        dlon = np.abs(lon_vals[1] - lon_vals[0]) if n_lon > 1 else 1.0
        
        for i in range(n_lat):
            lat1 = np.clip(lat_vals[i] - dlat/2, -89.99, 89.99)
            lat2 = np.clip(lat_vals[i] + dlat/2, -89.99, 89.99)
            for j in range(n_lon):
                lon1 = lon_vals[j] - dlon/2
                lon2 = lon_vals[j] + dlon/2
                
                lons = np.array([lon1, lon2, lon2, lon1])
                lats = np.array([lat1, lat1, lat2, lat2])
                area, _ = geod.polygon_area_perimeter(lons, lats)
                areas[i, j] = abs(area)
                
        return xr.DataArray(areas, coords=[('lat', lat_vals), ('lon', lon_vals)])

    # Load the trend cache before requiring inventory or raw data.
    if cache_file.exists():
        print(f"Loading cached {PLOT_VAR} trend for {region_str}...")
        with xr.open_dataset(cache_file) as ds_cache:
            trend_da = ds_cache["trend"].load()
            sig_da = ds_cache["trend_sig"].load()
    else:
        # Calculate and save grid-cell inventory.
        if not os.path.exists(inventory_file):
            print(f"🌊 Inventory file not found; calculating {PLOT_VAR} inventory from source data...")
            ds = xr.open_dataset(data_path)
            ds = adjust_coords(ds)
        
            lon_var = next((l for l in ['lon', 'longitude'] if l in ds.dims), 'lon')
            lat_var = next((l for l in ['lat', 'latitude'] if l in ds.dims), 'lat')
            depth_var = next((d for d in ['lev', 'depth', 'depth_std', 'olevel', 'z'] if d in ds.dims), None)
            time_var = next((t for t in ['year', 'time'] if t in ds.dims), 'time')
        
            # Select the target depth and spatial region.
            da = ds[nc_var_name].sel(
                **{depth_var: slice(depth_range[0], depth_range[1])},
                **{lat_var: slice(target_lat_range[0], target_lat_range[1])},
                **{lon_var: slice(target_lon_range[0], target_lon_range[1])}
            ).load()
        
            print("📏 Calculating grid-cell areas (m²)...")
            area_da = calculate_grid_areas(da[lat_var].values, da[lon_var].values)
            area_da = area_da.rename({'lat': lat_var, 'lon': lon_var})
        
            print("📏 Calculating layer thicknesses (m)...")
            z_vals = da[depth_var].values
            dz = np.diff(np.concatenate(([0], (z_vals[:-1] + z_vals[1:])/2, [z_vals[-1]*1.05])))
            dz_da = xr.DataArray(dz, coords={depth_var: z_vals}, dims=[depth_var])
        
            print("🧮 Calculating inventory (mol)...")
            density = 1025.0 
            volume = dz_da * area_da
            inventory_grid = da * density * volume * 1e-6
        
            var_inventory_2d = inventory_grid.sum(dim=depth_var, skipna=True) / 1e6
        
            land_mask = da.isnull().all(dim=depth_var)
            var_inventory_2d = xr.where(land_mask, np.nan, var_inventory_2d)
        
            var_inventory_2d.name = 'inventory'
            var_inventory_2d.attrs['units'] = '10^6 mol'
        
            print(f"💾 Saving grid-cell inventory to: {inventory_file}")
            var_inventory_2d.to_netcdf(inventory_file)
            ds.close()
        else:
            print(f"✅ Using existing inventory file: {inventory_file}")

        print(f"📈 Loading inventory data and calculating trends...")
        ds_inv = xr.open_dataset(inventory_file)
        var_integral = ds_inv['inventory']
        
        time_var = next((t for t in ['year', 'time'] if t in var_integral.dims), 'time')
        lat_var = next((l for l in ['lat', 'latitude'] if l in var_integral.dims), 'lat')
        lon_var = next((l for l in ['lon', 'longitude'] if l in var_integral.dims), 'lon')
        
        if time_var == 'time':
            try:
                years = var_integral.time.dt.year.values
            except AttributeError:
                years = np.floor(var_integral.time.values).astype(int)
            var_integral = var_integral.assign_coords(time=years).rename({'time': 'year'})
        
        # Select the analysis years and calculate annual means.
        var_integral = var_integral.sel(year=slice(start_year, end_year))
        da_yearly = var_integral.groupby('year').mean(dim='year', skipna=True)
        
        print("⏳ Calculating grid-cell linear trends and Mann-Kendall significance...")
        years_numeric = da_yearly.year.values
        mk_func = get_mk_wrapper(years_numeric)

        res_array = np.apply_along_axis(mk_func, axis=0, arr=da_yearly.values)
        trend_da = xr.DataArray(res_array[0] * 10, coords={lat_var: da_yearly[lat_var], lon_var: da_yearly[lon_var]}, dims=[lat_var, lon_var])
        sig_da = xr.DataArray(res_array[1], coords={lat_var: da_yearly[lat_var], lon_var: da_yearly[lon_var]}, dims=[lat_var, lon_var])

        print(f"Trend cache saved to: {cache_file}")
        ds_out = xr.Dataset({'trend': trend_da, 'trend_sig': sig_da})
        ds_out.to_netcdf(cache_file)
        ds_inv.close()

    # Plot the trend map.
    print(f"\n🎨 Plotting {PLOT_VAR} inventory trend...")
    lon_var = next((l for l in ['lon', 'longitude'] if l in trend_da.coords))
    lat_var = next((l for l in ['lat', 'latitude'] if l in trend_da.coords))
    lon_mesh, lat_mesh = np.meshgrid(trend_da[lon_var], trend_da[lat_var])

    def setup_map_axes(ax):
        """Configure map extent, land, and geographic tick labels."""
        ax.set_extent([target_lon_range[0], target_lon_range[1], target_lat_range[0], target_lat_range[1]], crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none', zorder=2)
        ax.set_xticks(np.arange(target_lon_range[0], target_lon_range[1]+1, 30), crs=ccrs.PlateCarree())
        ax.set_yticks(np.arange(target_lat_range[0], target_lat_range[1]+1, 10), crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
        ax.yaxis.set_major_formatter(LatitudeFormatter())
        ax.tick_params(axis='both', labelsize=14, labelcolor=text_color)

    # Trend map.
    print("   -> Plotting the trend map...")
    fig1 = plt.figure(figsize=(12, 3.8))
    ax1 = fig1.add_axes([0.08, 0.18, 0.78, 0.65], projection=ccrs.PlateCarree(central_longitude=210))
    ax1.set_rasterization_zorder(0)

    # Set fixed color levels for each nutrient.

    if PLOT_VAR == 'N':
        levels_trend = np.linspace(-7.5, 7.5, 11)
    elif PLOT_VAR == 'P':
        levels_trend = np.linspace(-0.45, 0.45, 11)

    trend_da = trend_da * 1e-3 # Convert to Gmol per decade.

    cf1 = ax1.contourf(lon_mesh, lat_mesh, trend_da.values, cmap='BrBG_r', levels=levels_trend, 
                       extend='both', transform=ccrs.PlateCarree(), zorder=-2)

    sig_mask_1 = np.where(np.isnan(trend_da.values), np.nan, (sig_da.values == 1).astype(int))
    ax1.contourf(lon_mesh, lat_mesh, sig_mask_1, levels=[0.5, 1.5], colors='none', 
                 hatches=['..'], transform=ccrs.PlateCarree(), zorder=-1)

    setup_map_axes(ax1)
    fig1.canvas.draw()
    map_pos1 = ax1.get_position()
    cbar1_ax = fig1.add_axes([map_pos1.x1 + 0.025, map_pos1.y0, 0.025, map_pos1.height])
    cbar1 = fig1.colorbar(cf1, cax=cbar1_ax, orientation='vertical')
    cbar1.set_label(r'Trend (Gmol decade$^{-1}$)', fontsize=15, color=text_color)
    cbar1.ax.tick_params(labelsize=13, labelcolor=text_color)

    ax1.set_title(f"{var_title} Inventory Trend", fontsize=18, pad=15, loc="center", color=text_color)

    panel_prefix = "c" if PLOT_VAR == "N" else "d"
    save_path1 = os.path.join(save_dir, f"{panel_prefix}_{PLOT_VAR}_True_Inventory_Trend_0_500m_{region_str}_Stippled{file_suffix}.svg")
    plt.savefig(save_path1, format='svg', dpi=600)
    plt.close(fig1)
    print(f"   ✓ Trend figure saved to: {save_path1}")

for nutrient in ("N", "P"):
    run_inventory_analysis(nutrient)