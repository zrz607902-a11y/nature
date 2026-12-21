'''Generate dissolved-oxygen trend sections and publication figures.'''
import os
from pathlib import Path
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import pymannkendall as mk
import warnings
from matplotlib.colors import TwoSlopeNorm
warnings.filterwarnings("ignore")
from matplotlib.ticker import FuncFormatter

def format_lon(x, pos):
    """Format longitude tick labels using east/west notation."""
    if x == 180:
        return '180°'
    elif x > 180:
        return f'{int(360 - x)}°W'
    else:
        return f'{int(x)}°E'
    
plt.rcParams['hatch.color'] = 'black'
plt.rcParams['hatch.linewidth'] = 0.005
plt.rcParams['svg.fonttype'] = 'path'

start_year, end_year = 1980, 2025
depth_range = (0, 500)

letter_color = "black"
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""

plt.rcParams['text.color'] = letter_color
plt.rcParams['axes.labelcolor'] = letter_color
plt.rcParams['axes.titlecolor'] = letter_color
# Keep tick marks visible even when tick-label text is hidden.
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

profile_name = "Equatorial_10"
target_lat_range = (-10, 10)
target_lon_range = (130, 290)

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig1"
save_dir = FIGURE_DIR
cache_dir = PROCESSED_DIR / "main" / "fig1"
save_dir.mkdir(parents=True, exist_ok=True)
cache_dir.mkdir(parents=True, exist_ok=True)

def adjust_longitude(ds):
    """Normalize longitude coordinates to 0-360 degrees and sort them."""
    ds_adj = ds.copy()
    lon_name = 'lon' if 'lon' in ds.coords else 'longitude'
    ds_adj[lon_name] = ds_adj[lon_name] % 360
    ds_adj = ds_adj.sortby(lon_name)
    return ds_adj

def compute_model_trend_xz(file_path, figname, depth_range, lat_range, lon_range, time_range, 
                              region_name, multiple=None, prod_name=None, 
                              plus_climat=False, force_recalc=False):
    
    """Calculate or load model trends for a longitude-depth section."""
    cache_profile = region_name.replace(" ", "_")
    cache_file = cache_dir / f"{figname}_{cache_profile}_{depth_range[0]}_{depth_range[1]}m_temp_data.nc"
    need_recalc = True
    
    if os.path.exists(cache_file) and not force_recalc:
        print(f"\n[{figname} - {region_name}] Loading trend cache...")
        ds_cache = xr.open_dataset(cache_file)
        if 'sig' in ds_cache.data_vars:
            trend_da = ds_cache['trend']
            sig_da = ds_cache['sig']
            data_mean = ds_cache['o2']
            need_recalc = False
            
    if need_recalc:
        print(f"\n[{figname} - {region_name}] Extracting data and running the Mann-Kendall test...")
        ds = xr.open_dataset(file_path)
        try: ds = adjust_longitude(ds)
        except NameError: pass 

        if prod_name is not None: ds = ds.sel(prod=prod_name)

        depth_var = 'lev' if 'lev' in ds.dims else 'depth_std' if 'depth_std' in ds.dims else 'depth'
        time_var = 'year' if 'year' in ds.dims else 'time'
        lat_var = 'lat' if 'lat' in ds.coords else 'latitude'
        lon_var = 'lon' if 'lon' in ds.coords else 'longitude'

        if time_var == 'year':
            ds = ds.sel(year=slice(time_range[0], time_range[1]))
        else:
            ds = ds.sel(time=slice(f"{time_range[0]}-01-01", f"{time_range[1]}-12-31"))

        target_var = next((v for v in ['o2', 'o2anom', 'oxygen', 'O2', 'o_an', 'oxy_conc', 'o_anom_an'] if v in ds.data_vars), None)
        
        data_sel = ds[target_var].sel(**{depth_var: slice(*depth_range)}, 
                                      **{lat_var: slice(*lat_range)}, 
                                      **{lon_var: slice(*lon_range)})
        if multiple is not None: data_sel = data_sel * multiple
        
        data_lat_avg = data_sel.mean(dim=lat_var, skipna=True).transpose(time_var, depth_var, lon_var)
        
        data_mean = data_lat_avg.mean(dim=time_var, skipna=True).transpose(depth_var, lon_var)

        if plus_climat:
            climat_path = str(RAW_DATA_DIR / "WOA23" / "woa23_all_o00_01.nc")
            try:
                ds_clim = xr.open_dataset(climat_path, decode_times=False)
                ds_clim = adjust_longitude(ds_clim)
                clim_var = 'o_an' if 'o_an' in ds_clim else 'o2'
                clim_depth_var = 'depth' if 'depth' in ds_clim.dims else 'lev'
                
                target_depths = data_mean[depth_var]
                ds_clim_aligned = ds_clim.sel(**{clim_depth_var: target_depths}, method='nearest', tolerance=1.0)
                ds_clim_sel = ds_clim_aligned.sel(lat=slice(*lat_range), lon=slice(*lon_range))
                ds_clim_mean = ds_clim_sel.mean(dim='lat', skipna=True)
                if 'time' in ds_clim_mean.dims: ds_clim_mean = ds_clim_mean.mean(dim='time', skipna=True)
                    
                clim_vals = ds_clim_mean[clim_var].values
                if data_mean.shape == clim_vals.shape:
                    data_mean.values = data_mean.values + clim_vals
            except Exception as e: print(f"[{figname}] Could not add the climatology: {e}")

        time_years = data_lat_avg.year.values if time_var == 'year' else data_lat_avg.time.dt.year.values

        def mk_trend_func(x):
            """Calculate the linear trend and Mann-Kendall significance for one time series."""
            if np.all(np.isnan(x)): return np.nan, np.nan
            try:
                res = mk.original_test(x)
                slope = np.polyfit(time_years, x, 1)[0]
                sig = 1 if res.p < 0.05 else 0
                return slope, sig
            except: return np.nan, np.nan

        res_array = np.apply_along_axis(mk_trend_func, axis=0, arr=data_lat_avg.values)
        
        trend_da = xr.DataArray(res_array[0], coords={'depth': data_lat_avg[depth_var].values, 'lon': data_lat_avg[lon_var].values}, dims=['depth', 'lon'])
        sig_da = xr.DataArray(res_array[1], coords={'depth': data_lat_avg[depth_var].values, 'lon': data_lat_avg[lon_var].values}, dims=['depth', 'lon'])
        
        if depth_var != 'depth':
            data_mean = data_mean.rename({depth_var: 'depth'})
        if lon_var != 'lon':
            data_mean = data_mean.rename({lon_var: 'lon'})

        ds_out = xr.Dataset({'trend': trend_da, 'sig': sig_da, 'o2': data_mean})
        ds_out.to_netcdf(cache_file)

    return trend_da, sig_da, data_mean

products_info = {
    'Jingwei': {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "Jingwei_o2map_v1.2_WOD25_ShipArgo_with_correction_5500m_sjtu_jingwei.nc"), 'is_anomaly': False},
    'GT-ML':   {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "GTML_o2_g1x1z102_NCEI_EN4C14_I24RF_196501-202512.nc"),   'is_anomaly': False},
    'UW-ML':   {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "UWML_WOAdepth_gobai-o2-godip-do-v1.2_fixed_time.nc"),   'is_anomaly': False},
    'IAP':     {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "IAP_WOAdepth_oxygen_1960_2025.nc"),   'is_anomaly': False},
    'NCEI':    {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "NCEI_w25_o_19652025_yearly_anomaly_NCEI.nc"),    'is_anomaly': True},  
    'UTAS':    {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "UTAS_o_annual_mean_depth_NCEI_Roach_Bindoff_1965_2025.nc"),    'is_anomaly': True},  
    'GT-OI':   {'path': str(RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025" / "GTOI_o2anom_g1x1z67_NCEI_Ito22_1965-2025.nc"),   'is_anomaly': True}   
}

ensemble_members = ['Jingwei', 'GT-ML', 'UW-ML', 'IAP', 'NCEI', 'UTAS', 'GT-OI']
time_range = (start_year, end_year)

regions_config = {
    f'{profile_name}_Profile': {
        'lat_range': target_lat_range, 
        'lon_range': target_lon_range, 
        'desc': f'Lat: {target_lat_range[0]}° to {target_lat_range[1]}°, Lon: {target_lon_range[0]}°E-{target_lon_range[1]}°E'
    }
}

for reg_name, reg_params in regions_config.items():
    print(f"\n" + "="*50)
    print(f"Processing section: {reg_name} ({reg_params['desc']})")
    print("="*50)
    
    current_lat_range = reg_params['lat_range']
    current_lon_range = reg_params['lon_range']
    current_desc = reg_params['desc']
    
    
    trend_list, sig_list, mean_list = [], [], []
    lon_common, depth_common = None, None

    for prod_name in ensemble_members:
        info = products_info[prod_name]
        
        t_da, s_da, m_da = compute_model_trend_xz(
            file_path=info['path'], 
            figname=prod_name, 
            depth_range=depth_range, 
            lat_range=current_lat_range, 
            lon_range=current_lon_range, 
            time_range=time_range,
            region_name=reg_name,          
            plus_climat=info['is_anomaly'],
            force_recalc=False  
        )
        
        if lon_common is None:
            lon_common = t_da.lon.values
            depth_common = t_da.depth.values
            
        t_da = t_da.interp(lon=lon_common, depth=depth_common)
        s_da = s_da.interp(lon=lon_common, depth=depth_common)
        m_da = m_da.interp(lon=lon_common, depth=depth_common)
        
        trend_list.append(t_da)
        sig_list.append(s_da) 
        mean_list.append(m_da)

    min_valid_models = 5
    print(f"\nGenerating the ensemble mean (significance threshold: < {min_valid_models} models)...")

    concat_trend = xr.concat(trend_list, dim='prod')
    concat_sig = xr.concat(sig_list, dim='prod') 
    valid_count = concat_sig.sum(dim='prod', skipna=True)

    ens_trend_raw = concat_trend.mean(dim='prod', skipna=True)
    ens_mean  = xr.concat(mean_list, dim='prod').mean(dim='prod', skipna=True)

    plt.figure(figsize=(24, 5))
    ax = plt.gca()
    ax.set_facecolor('lightgray')
    ax.set_rasterization_zorder(0)
    
    levels = np.linspace(-5, 5, 41)
    cf = plt.contourf(lon_common, depth_common, ens_trend_raw * 10, 
                      cmap='RdBu_r', levels=levels, extend='both', zorder=-2)

    ens_sig_mask = np.where(np.isnan(ens_trend_raw.values), np.nan, (valid_count >= min_valid_models).astype(int))
    
    plt.contourf(lon_common, depth_common, ens_sig_mask, 
                 levels=[0.5, 1.5], colors='none', hatches=['.'], zorder=-1)

    cs = plt.contour(lon_common, depth_common, ens_mean, 
                     levels=[20, 60], colors='cyan', linewidths=2.0, alpha=0.9)
    plt.clabel(cs, inline=True, fontsize=20, fmt='%d')

    cbar = plt.colorbar(cf, label=r'$\mu\mathrm{mol}\,\mathrm{kg}^{-1}\,\mathrm{dec}^{-1}$', pad=0.026)
    cbar.ax.tick_params(labelsize=20, color='black', labelcolor=letter_color)
    plt.setp(cbar.ax.get_yticklabels(), color=letter_color)
    cbar.ax.yaxis.label.set_size(25)
    cbar.ax.yaxis.label.set_color(letter_color)

    plt.xlabel('Longitude', fontsize=30)
    plt.ylabel('Depth (m)', fontsize=30)
    plt.xticks(np.arange(150, 290, 30),fontsize=20)
    plt.gca().xaxis.set_major_formatter(FuncFormatter(format_lon))
    plt.yticks(fontsize=20, color=letter_color)
    plt.gca().tick_params(axis='both', which='both', color='black', labelcolor=letter_color)
    plt.gca().invert_yaxis()
    
    if profile_name == "Equatorial":
         plt.title(f'Equatorial Section (0°)', fontsize=22, pad=15)
    elif profile_name == "Equatorial_10":
        plt.title(f'Equatorial Band (10°S - 10°N)', fontsize=22, pad=15)
    else:
        plt.title(f'Ensemble Mean DO Trend | {profile_name} Profile\n({current_desc} | Sig. models $\\geq$ {min_valid_models})', fontsize=22, pad=15)

    ens_save_path = str(save_dir / f'b_equatorial_band_ensemble{file_suffix}.svg')
    plt.savefig(ens_save_path, format='svg', dpi=600, bbox_inches='tight')
    plt.close()
    
    print(f"Finished processing {reg_name}. Ensemble figure saved to: {ens_save_path}\n")