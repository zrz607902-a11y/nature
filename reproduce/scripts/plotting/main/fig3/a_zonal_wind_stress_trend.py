"""Calculate and plot ORAS5 wind-stress trends with mean wind vectors."""
import os
from pathlib import Path
import glob
import time
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pymannkendall as mk
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import warnings
warnings.filterwarnings("ignore")
 
plt.rcParams['hatch.color'] = 'black'   
plt.rcParams['hatch.linewidth'] = 0.5   
plt.rcParams['svg.fonttype'] = 'path'

# Input and output paths.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
base_dir_u = RAW_DATA_DIR / "ORAS5_standardized_all" / "Zonal_wind_stress"
base_dir_v = RAW_DATA_DIR / "ORAS5_standardized_all" / "Meridional_wind_stress"
save_dir = PROJECT_ROOT / "figures" / "main" / "fig3"
cache_dir = PROJECT_ROOT / "data" / "processed" / "main" / "fig3"

letter_color = 'black'
no_letters = str(letter_color).lower() in {'none', 'transparent', 'white'}
file_suffix = '_no_letters' if no_letters else ''
text_color = 'none' if str(letter_color).lower() in {'none', 'transparent'} else letter_color
plt.rcParams.update({'text.color': text_color, 'axes.labelcolor': text_color, 'axes.titlecolor': text_color})

os.makedirs(save_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)

# Analysis region.
lat_range = [-20, 20]
lon_range = [130, 290]
years = np.arange(1980, 2026) 

months_dirs = [
    'January', 'February', 'March', 'April', 'May', 'June', 
    'July', 'August', 'September', 'October', 'November', 'December'
]

# Cache for trend and mean wind components.
cache_file = os.path.join(cache_dir, "ORAS5_WindStress_Trend_MeanClim_130_290_cache.nc")

# Helper functions.

def adjust_coords(ds):
    """Normalize longitude and latitude coordinates."""
    ds_adj = ds.copy()
    lon_name = 'lon_std'
    lat_name = 'lat_std'
    ds_adj[lon_name] = ds_adj[lon_name] % 360
    ds_adj = ds_adj.sortby(lon_name)
    ds_adj = ds_adj.sortby(lat_name)
    return ds_adj

def get_mk_wrapper(time_numeric):
    """Create a Mann-Kendall trend function for grid-cell series."""
    def mk_wrapper(x):
        """Calculate the linear slope and Mann-Kendall significance."""
        valid_idx = ~np.isnan(x)
        if valid_idx.sum() < 10:  
            return np.nan, np.nan
        try:
            x_valid = x[valid_idx]
            y_valid = time_numeric[valid_idx]
            res = mk.original_test(x_valid)
            slope = np.polyfit(y_valid, x_valid, 1)[0]
            sig = 1 if res.p < 0.05 else 0
            return slope, sig
        except:
            return np.nan, np.nan
    return mk_wrapper

# Load data, calculate trends, and cache results.

if os.path.exists(cache_file):
    print(f"Loading cached wind-stress trends...")
    ds_cache = xr.open_dataset(cache_file)
    trend_da = ds_cache['trend']
    sig_da = ds_cache['trend_sig']
    u_mean_da = ds_cache['u_mean']
    v_mean_da = ds_cache['v_mean']
else:
    print("Cache not found; loading monthly ORAS5 U and V wind-stress data...")
    yearly_u_list = []
    yearly_v_list = []

    for year in years:
        monthly_u = []
        monthly_v = []
        for m_idx, m_name in enumerate(months_dirs):
            yyyymm = f"{year}{m_idx+1:02d}"
            pattern_u = os.path.join(base_dir_u, m_name, f"sozotaux_control_monthly_highres_2D_{yyyymm}_*.nc")
            pattern_v = os.path.join(base_dir_v, m_name, f"sometauy_control_monthly_highres_2D_{yyyymm}_*.nc")
            
            files_u = glob.glob(pattern_u)
            files_v = glob.glob(pattern_v)
            
            if not files_u or not files_v:
                continue
                
            max_retries = 5  
            success = False
            for attempt in range(max_retries):
                try:
                    ds_u = xr.open_dataset(files_u[0])
                    ds_u = adjust_coords(ds_u)
                    da_u_month = ds_u['sozotaux'].sel(lat_std=slice(*lat_range), lon_std=slice(*lon_range)).load()
                    monthly_u.append(da_u_month)
                    ds_u.close()
                    
                    ds_v = xr.open_dataset(files_v[0])
                    ds_v = adjust_coords(ds_v)
                    da_v_month = ds_v['sometauy'].sel(lat_std=slice(*lat_range), lon_std=slice(*lon_range)).load()
                    monthly_v.append(da_v_month)
                    ds_v.close()
                    
                    success = True
                    break 
                except Exception as e:
                    print(f"  Could not read {yyyymm}: {e}")
                    if attempt < max_retries - 1: time.sleep(2)
            
        if len(monthly_u) > 0:
            # Calculate annual means for both components.
            da_year_u = xr.concat(monthly_u, dim='time_counter').mean(dim='time_counter', skipna=True).assign_coords(year=year)
            da_year_v = xr.concat(monthly_v, dim='time_counter').mean(dim='time_counter', skipna=True).assign_coords(year=year)
            yearly_u_list.append(da_year_u)
            yearly_v_list.append(da_year_v)
            print(f"   Aggregated U/V data for {year} ({len(monthly_u)}/12 months available).")
        else:
            print(f"  No valid monthly data for {year}.")

    print("\nCalculating mean wind components and trends...")
    da_taux = xr.concat(yearly_u_list, dim='year')
    da_tauy = xr.concat(yearly_v_list, dim='year')
    
    # Calculate mean wind components for the quiver overlay.
    u_mean_da = da_taux.mean(dim='year', skipna=True)
    v_mean_da = da_tauy.mean(dim='year', skipna=True)
    
    # Calculate the Mann-Kendall trend.
    years_numeric = da_taux.year.values
    mk_func = get_mk_wrapper(years_numeric)
    res_array = np.apply_along_axis(mk_func, axis=0, arr=da_taux.values)
    trend_da = xr.DataArray(res_array[0] * 10, coords={'lat_std': da_taux.lat_std, 'lon_std': da_taux.lon_std}, dims=['lat_std', 'lon_std'])
    sig_da = xr.DataArray(res_array[1], coords={'lat_std': da_taux.lat_std, 'lon_std': da_taux.lon_std}, dims=['lat_std', 'lon_std'])

    print(f"Trend cache saved to: {cache_file}")
    ds_out = xr.Dataset({
        'trend': trend_da, 'trend_sig': sig_da, 
        'u_mean': u_mean_da, 'v_mean': v_mean_da
    })
    ds_out.to_netcdf(cache_file)

# Plot the trend map.

print("\nPlotting the ORAS5 wind-stress trend...")
lon_mesh, lat_mesh = np.meshgrid(trend_da.lon_std, trend_da.lat_std)

def setup_map_axes(ax):
    """Configure map extent, land, and geographic tick labels."""
    ax.set_extent([130, 290, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none', zorder=2)
    ax.set_xticks(np.arange(130, 291, 30), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-20, 21, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis='both', labelsize=14, labelcolor=text_color)

# Subsample the mean wind field for the quiver overlay.
step = 5  
x_q = lon_mesh[::step, ::step]
y_q = lat_mesh[::step, ::step]
u_q = u_mean_da.values[::step, ::step]
v_q = v_mean_da.values[::step, ::step]

# Trend map with mean wind vectors.
print("   -> Plotting the trend map...")
fig1 = plt.figure(figsize=(12, 3.8))
ax1 = fig1.add_axes([0.08, 0.18, 0.78, 0.65], projection=ccrs.PlateCarree(central_longitude=210))
ax1.set_rasterization_zorder(0)

vmax_trend = 0.02 
levels_trend = np.linspace(-0.0075, 0.0075, 11)

cf1 = ax1.contourf(lon_mesh, lat_mesh, trend_da.values, cmap='RdBu_r', levels=levels_trend, 
                   extend='both', transform=ccrs.PlateCarree(), zorder=-2)

sig_mask_1 = np.where(np.isnan(trend_da.values), np.nan, (sig_da.values == 1).astype(int))
ax1.contourf(lon_mesh, lat_mesh, sig_mask_1, levels=[0.5, 1.5], colors='none', 
             hatches=['..'], transform=ccrs.PlateCarree(), zorder=-1)

# Overlay the mean wind vectors.

Q1 = ax1.quiver(x_q, y_q, u_q, v_q, transform=ccrs.PlateCarree(),
                scale=2.0, width=0.002, headwidth=4, headlength=5, color='black', alpha=0.7, zorder=3)
# Add a reference vector.
ax1.quiverkey(Q1, X=0.80, Y=1.08, U=0.05, label='0.05 N/m$^2$', labelpos='E', coordinates='axes', fontproperties={'size': 12}, labelcolor=text_color)

setup_map_axes(ax1)
fig1.canvas.draw()
map_pos1 = ax1.get_position()
cbar1_ax = fig1.add_axes([map_pos1.x1 + 0.025, map_pos1.y0, 0.025, map_pos1.height])
cbar1 = fig1.colorbar(cf1, cax=cbar1_ax, orientation='vertical')
cbar1.set_label(r'Trend (N/m$^2$ decade$^{-1}$)', fontsize=15, color=text_color)
cbar1.ax.tick_params(labelsize=13, labelcolor=text_color)

title_str1 = "Zonal Wind Stress Trend"
ax1.set_title(title_str1, fontsize=18, pad=15, loc="center", color=text_color)

save_path1 = os.path.join(save_dir, f"a_ORAS5_sozotaux_Trend_1980_2025_with_Arrows{file_suffix}.svg")
fig1.savefig(save_path1, format='svg', dpi=600, bbox_inches='tight')
plt.close(fig1)
print(f"Trend figure saved to: {save_path1}")