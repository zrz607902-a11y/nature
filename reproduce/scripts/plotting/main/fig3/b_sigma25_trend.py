"""Calculate and plot the trend of the EN4 potential-density surface depth."""
import os
from pathlib import Path
import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymannkendall as mk
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
import gsw
import warnings
import time
warnings.filterwarnings("ignore")

plt.rcParams['hatch.color'] = 'black'   
plt.rcParams['hatch.linewidth'] = 0.5   
plt.rcParams['svg.fonttype'] = 'path'

# Paths and analysis settings.
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
data_dir = RAW_DATA_DIR / "EN4" / "depth_std" / "quadratic_yearly"
save_dir = PROJECT_ROOT / "figures" / "main" / "fig3"
cache_dir = PROJECT_ROOT / "data" / "processed" / "main" / "fig3"

os.makedirs(save_dir, exist_ok=True)
os.makedirs(cache_dir, exist_ok=True)

lat_range = [-20, 20]
lon_range = [130, 290]
years = np.arange(1980, 2025 + 1) 

# Select the target potential-density surface.
target_sig = 25.0 
letter_color = 'black'
no_letters = str(letter_color).lower() in {'none', 'transparent', 'white'}
file_suffix = '_no_letters' if no_letters else ''
text_color = 'none' if str(letter_color).lower() in {'none', 'transparent'} else letter_color
plt.rcParams.update({'text.color': text_color, 'axes.labelcolor': text_color, 'axes.titlecolor': text_color})

# The target density is included in the cache filename.
cache_file = os.path.join(cache_dir, f"EN4_Sigma_{target_sig}_Trend_130_290_cache.nc")

# Coordinate, isopycnal, and trend helpers.

def adjust_coords(ds):
    """Normalize longitude and latitude coordinates."""
    ds_adj = ds.copy()
    lon_name = 'lon' if 'lon' in ds.coords else 'longitude'
    ds_adj[lon_name] = ds_adj[lon_name] % 360
    ds_adj = ds_adj.sortby(lon_name)
    lat_name = 'lat' if 'lat' in ds.coords else 'latitude'
    ds_adj = ds_adj.sortby(lat_name)
    return ds_adj

def calc_isopycnal_depth(sigma_da, depth_var, target):
    """Vectorize the search for the target isopycnal depth."""
    sig_diff = sigma_da - target
    sig_diff_shift = sig_diff.shift(**{depth_var: -1})
    
    # Find crossings from below to above the target density.
    crossings = (sig_diff <= 0) & (sig_diff_shift > 0)

    z1 = sigma_da[depth_var].broadcast_like(sig_diff).where(crossings)
    z2 = sigma_da[depth_var].shift(**{depth_var: -1}).broadcast_like(sig_diff).where(crossings)
    s1 = sig_diff.where(crossings)
    s2 = sig_diff_shift.where(crossings)

    # Linearly interpolate the crossing depth.
    iso_depth = z1 - s1 * (z2 - z1) / (s2 - s1)
    iso_depth = iso_depth.max(dim=depth_var, skipna=True) 
    
    # Mask columns that do not contain the target density.
    iso_depth = iso_depth.where(sigma_da.max(dim=depth_var) >= target)
    iso_depth = iso_depth.where(sigma_da.min(dim=depth_var) <= target)
    return iso_depth

def get_mk_wrapper(time_numeric):
    """Create a Mann-Kendall trend function for grid-cell series."""
    def mk_wrapper(x):
        """Calculate the linear slope and Mann-Kendall significance."""
        valid_idx = ~np.isnan(x)
        if valid_idx.sum() < 10: return np.nan, np.nan
        try:
            x_valid, y_valid = x[valid_idx], time_numeric[valid_idx]
            res = mk.original_test(x_valid)
            slope = np.polyfit(y_valid, x_valid, 1)[0]
            sig = 1 if res.p < 0.05 else 0
            return slope, sig
        except: return np.nan, np.nan
    return mk_wrapper

# Load EN4 data and calculate the trend.

if os.path.exists(cache_file):
    print(f"🚀 Loading cached Sigma_0={target_sig} trend...")
    ds_cache = xr.open_dataset(cache_file)
    trend_da = ds_cache['trend']
    sig_da = ds_cache['trend_sig']
else:
    print(f"🚀 Loading EN4 data and calculating Sigma_0={target_sig}...")
    iso_yearly_list = []

    for year in years:
        filepath = os.path.join(data_dir, f"quadratic_{year}.nc")
        if not os.path.exists(filepath): continue
        
        max_retries = 5  
        success = False
        
        for attempt in range(max_retries):
            try:
                ds = xr.open_dataset(filepath)
                ds = adjust_coords(ds)
                
                temp_var = 'temperature' if 'temperature' in ds.data_vars else 'temp' if 'temp' in ds.data_vars else 't'
                salt_var = 'salinity' if 'salinity' in ds.data_vars else 'salt' if 'salt' in ds.data_vars else 's'
                depth_var = 'depth' if 'depth' in ds.dims else 'depth_std' if 'depth_std' in ds.dims else 'lev'
                
                # Select the analysis region and convert temperature to Celsius.
                da_pt = ds[temp_var].sel(lat=slice(*lat_range), lon=slice(*lon_range), **{depth_var: slice(0, 500)}).load() - 273.15 
                da_sp = ds[salt_var].sel(lat=slice(*lat_range), lon=slice(*lon_range), **{depth_var: slice(0, 500)}).load()
                
                # Convert in-situ temperature and practical salinity to potential density.
                p = gsw.p_from_z(-da_pt[depth_var], da_pt.lat)
                SA = gsw.SA_from_SP(da_sp, p, da_sp.lon, da_sp.lat)
                CT = gsw.CT_from_pt(SA, da_pt)
                sigma0 = gsw.sigma0(SA, CT)
                
                # Calculate the target isopycnal depth.
                iso_month = calc_isopycnal_depth(sigma0, depth_var, target_sig)
                iso_year = iso_month.mean(dim='time', skipna=True).assign_coords(year=year)
                iso_yearly_list.append(iso_year)
                
                ds.close()
                success = True
                break 
                
            except Exception as e:
                print(f"  Warning: attempt {attempt + 1} failed for {year}: {e}")
                try: ds.close() 
                except: pass
                if attempt < max_retries - 1:
                    print("  Storage busy; retrying in 5 seconds...")
                    time.sleep(5)
        if not success: continue

    print(f"\n⏳ Calculating the Mann-Kendall trend...")
    da_iso = xr.concat(iso_yearly_list, dim='year')
    
    # Calculate the Mann-Kendall trend.
    years_numeric = da_iso.year.values
    mk_func = get_mk_wrapper(years_numeric)
    res = np.apply_along_axis(mk_func, axis=0, arr=da_iso.values)
    trend_da = xr.DataArray(res[0] * 10, coords={'lat': da_iso.lat, 'lon': da_iso.lon}, dims=['lat', 'lon'])
    sig_da = xr.DataArray(res[1], coords={'lat': da_iso.lat, 'lon': da_iso.lon}, dims=['lat', 'lon'])

    # Save trend results to the cache.
    ds_cache = xr.Dataset({
        'trend': trend_da, 'trend_sig': sig_da
    })
    ds_cache.to_netcdf(cache_file)
    print(f"Trend cache saved to {cache_file}.")

# Plot the trend map.

print(f"\nPlotting the Sigma_0={target_sig} trend map...")

def setup_map_axes(ax):
    """Configure map extent, land, and geographic tick labels."""
    ax.set_extent([130, 290, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='lightgray', edgecolor='none', zorder=2)
    ax.set_xticks(np.arange(130, 291, 30), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-20, 21, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis='both', labelsize=14, labelcolor=text_color)

lon_mesh, lat_mesh = np.meshgrid(trend_da.lon, trend_da.lat)

# Trend map.
fig1 = plt.figure(figsize=(12, 3.8))
ax1 = fig1.add_axes([0.08, 0.18, 0.78, 0.65], projection=ccrs.PlateCarree(central_longitude=210))
ax1.set_rasterization_zorder(0)

levels_trend = np.linspace(-10, 10, 11) 
cf1 = ax1.contourf(lon_mesh, lat_mesh, trend_da.values, cmap='PRGn', levels=levels_trend, extend='both', transform=ccrs.PlateCarree(), zorder=-2)

sig_mask_1 = np.where(np.isnan(trend_da.values), np.nan, (sig_da.values == 1).astype(int))
ax1.contourf(lon_mesh, lat_mesh, sig_mask_1, levels=[0.5, 1.5], colors='none', hatches=['..'], transform=ccrs.PlateCarree(), zorder=-1)

setup_map_axes(ax1)
fig1.canvas.draw()
map_pos1 = ax1.get_position()
cbar1_ax = fig1.add_axes([map_pos1.x1 + 0.025, map_pos1.y0, 0.025, map_pos1.height])
cbar1 = fig1.colorbar(cf1, cax=cbar1_ax, orientation='vertical')
cbar1.set_label('Trend (m per decade)', fontsize=15, color=text_color)
cbar1.ax.tick_params(labelsize=13, labelcolor=text_color)
ax1.set_title(rf"Depth of $\sigma_0={target_sig}$ Isopycnal Trend", fontsize=18, pad=15, color=text_color)

save_path1 = os.path.join(save_dir, f"b_EN4_Sigma{target_sig}_Trend_1980_2025_Stippled{file_suffix}.svg")
plt.savefig(save_path1, format='svg', dpi=600)
plt.close(fig1)
print(f"   Trend figure saved to: {save_path1}")