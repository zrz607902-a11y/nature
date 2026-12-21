"""Plot absolute upper-boundary depths of OMZ20 and OMZ60."""
import os
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import xarray as xr
import pymannkendall as mk
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator
from scipy.stats import t

warnings.filterwarnings("ignore")

# Configuration
start_year, end_year = 1980, 2025
# Global font colour. Set to "none" (or "transparent") to hide all text.
# Hidden-text figures receive a _no_letters suffix and never overwrite originals.
letter_color = "black"
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""

target_lat_range = [-10, 10]
target_lon_range = [210, 290]

plot_depth_range = [0, 1000]
thresholds = [20, 60]

color_themes = {
    20: {"main": "#d62728", "trend": "darkred", "shade": "#d62728"},
    60: {"main": "#1f77b4", "trend": "navy", "shade": "#1f77b4"},
}

# All individual products are grey, and are distinguished by marker and line.
product_styles = {
    "Jingwei": {"marker": "D", "linestyle": "-"},
    "GT-ML": {"marker": "s", "linestyle": "-"},
    "UW-ML": {"marker": "^", "linestyle": "-"},
    "IAP": {"marker": "v", "linestyle": "-"},
    "NCEI": {"marker": "<", "linestyle": "--"},
    "UTAS": {"marker": ">", "linestyle": "--"},
    "GT-OI": {"marker": "*", "linestyle": "-"},
}
product_color = "#b8b8b8"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig2"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig2"
cache_dir = PROCESSED_DIR
save_img_dir = FIGURE_DIR
cache_dir.mkdir(parents=True, exist_ok=True)
save_img_dir.mkdir(parents=True, exist_ok=True)

products_info = {
    "Jingwei": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/Jingwei_o2map_v1.2_WOD25_ShipArgo_with_correction_5500m_sjtu_jingwei.nc", "is_anomaly": False},
    "GT-ML": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/GTML_o2_g1x1z102_NCEI_EN4C14_I24RF_196501-202512.nc", "is_anomaly": False},
    "UW-ML": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/UWML_WOAdepth_gobai-o2-godip-do-v1.2_fixed_time.nc", "is_anomaly": False},
    "IAP": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/IAP_WOAdepth_oxygen_1960_2025.nc", "is_anomaly": False},
    "NCEI": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/NCEI_w25_o_19652025_yearly_anomaly_NCEI.nc", "is_anomaly": True},
    "UTAS": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/UTAS_o_annual_mean_depth_NCEI_Roach_Bindoff_1965_2025.nc", "is_anomaly": True},
    "GT-OI": {"path": RAW_DATA_DIR / "oxygen/DO/update_1960-2025/GTOI_o2anom_g1x1z67_NCEI_Ito22_1965-2025.nc", "is_anomaly": True},
}

def adjust_longitude(ds):
    """Normalize longitude and latitude coordinates."""
    ds_adj = ds.copy()
    lon_name = "lon" if "lon" in ds.coords else "longitude"
    lat_name = "lat" if "lat" in ds.coords else "latitude"
    ds_adj[lon_name] = ds_adj[lon_name] % 360
    return ds_adj.sortby(lon_name).sortby(lat_name)

def calc_omz_depth(do_da, depth_var, target):
    """Interpolate the shallowest downward crossing of an oxygen threshold."""
    do_diff = do_da - target
    do_diff_shift = do_diff.shift(**{depth_var: -1})
    crossings = (do_diff >= 0) & (do_diff_shift < 0)

    z1 = do_da[depth_var].broadcast_like(do_diff).where(crossings)
    z2 = (
        do_da[depth_var]
        .shift(**{depth_var: -1})
        .broadcast_like(do_diff)
        .where(crossings)
    )
    s1 = do_diff.where(crossings)
    s2 = do_diff_shift.where(crossings)
    omz_depth = (z1 - s1 * (z2 - z1) / (s2 - s1)).min(
        dim=depth_var, skipna=True
    )
    omz_depth = omz_depth.where(do_da.max(dim=depth_var) >= target)
    return omz_depth.where(do_da.min(dim=depth_var) <= target)

def load_climatology():
    """Load WOA23 oxygen climatology for anomaly conversion."""
    climat_path = RAW_DATA_DIR / "WOA23" / "woa23_all_o00_01.nc"
    if not os.path.exists(climat_path):
        raise FileNotFoundError(
            "WOA23 climatology is required to convert anomaly products to "
            f"absolute oxygen: {climat_path}"
        )
    ds_clim = adjust_longitude(xr.open_dataset(climat_path, decode_times=False))
    clim_var = "o_an" if "o_an" in ds_clim else "o2"
    clim_depth_var = "depth" if "depth" in ds_clim.dims else "lev"
    return ds_clim, clim_var, clim_depth_var

def calculate_absolute_series(target_do):
    """Calculate annual absolute OMZ depths for all available products."""
    yearly_series = {}
    needs_climatology = any(
        info["is_anomaly"] and os.path.exists(info["path"])
        for info in products_info.values()
    )
    if needs_climatology:
        ds_clim, clim_var, clim_depth_var = load_climatology()
    else:
        ds_clim = None

    try:
        for name, info in products_info.items():
            if not os.path.exists(info["path"]):
                print(f"  Warning: skipping missing product {name}: {info['path']}")
                continue

            print(f"  Extracting {name}")
            with adjust_longitude(xr.open_dataset(info["path"])) as ds:
                depth_var = next(
                    (d for d in ["lev", "depth_std", "depth", "z"] if d in ds.dims),
                    None,
                )
                time_var = next((v for v in ["year", "time"] if v in ds.dims), None)
                lat_var = next(
                    (v for v in ["lat", "latitude"] if v in ds.coords), None
                )
                lon_var = next(
                    (v for v in ["lon", "longitude"] if v in ds.coords), None
                )
                if None in (depth_var, time_var, lat_var, lon_var):
                    raise ValueError(f"Could not identify dimensions for {name}")

                if time_var == "year":
                    ds_sel = ds.sel(year=slice(start_year, end_year))
                else:
                    ds_sel = ds.sel(
                        time=slice(f"{start_year}-01-01", f"{end_year}-12-31")
                    )
                ds_sel = ds_sel.sel(
                    **{
                        lat_var: slice(*target_lat_range),
                        lon_var: slice(*target_lon_range),
                        depth_var: slice(*plot_depth_range),
                    }
                )
                oxygen_var = next(
                    (
                        v
                        for v in [
                            "o2",
                            "o2anom",
                            "oxygen",
                            "O2",
                            "o_an",
                            "oxy_conc",
                            "o_anom_an",
                        ]
                        if v in ds_sel.data_vars
                    ),
                    None,
                )
                if oxygen_var is None:
                    raise ValueError(f"Could not identify oxygen variable for {name}")

                da_do = ds_sel[oxygen_var].load()
                if time_var == "time":
                    da_do = da_do.groupby("time.year").mean(dim="time")

                if info["is_anomaly"]:
                    clim = ds_clim[clim_var].sel(
                        **{
                            clim_depth_var: da_do[depth_var],
                            "lat": da_do[lat_var],
                            "lon": da_do[lon_var],
                        },
                        method="nearest",
                    )
                    for dim in ["time", "month"]:
                        if dim in clim.dims:
                            clim = clim.squeeze(dim, drop=True)
                    if clim_depth_var != depth_var:
                        clim = clim.rename({clim_depth_var: depth_var})
                    clim = clim.assign_coords(
                        {
                            depth_var: da_do[depth_var],
                            lat_var: da_do[lat_var],
                            lon_var: da_do[lon_var],
                        }
                    )
                    da_do = da_do + clim

                depth = calc_omz_depth(da_do, depth_var, target_do)
                yearly_series[name] = depth.mean(
                    dim=[lat_var, lon_var], skipna=True
                ).to_pandas()
    finally:
        if ds_clim is not None:
            ds_clim.close()

    if not yearly_series:
        raise RuntimeError("No product data were available for plotting")

    df_yearly = pd.DataFrame(yearly_series)
    df_yearly.index = pd.to_datetime([f"{int(y)}-07-01" for y in df_yearly.index])
    return df_yearly.sort_index()

def read_absolute_series_cache(cache_file):
    """Read a CSV-derived or native OMZ depth NetCDF cache as a yearly DataFrame."""
    with xr.open_dataset(cache_file) as ds_cache:
        frame = ds_cache.to_dataframe().reset_index()
        dimensions = list(ds_cache.dims)

    if frame.empty:
        raise ValueError(f"OMZ depth cache is empty: {cache_file}")

    preferred_names = {
        "unnamed: 0", "index", "date", "datetime", "time", "year"
    }
    date_column = next(
        (column for column in frame.columns if str(column).strip().lower() in preferred_names),
        None,
    )

    if date_column is None:
        for column in frame.columns:
            parsed = pd.to_datetime(frame[column], errors="coerce")
            if parsed.notna().mean() >= 0.95:
                date_column = column
                break

    if date_column is None:
        raise ValueError(
            f"Could not identify the date/year column in NetCDF cache: {cache_file}"
        )

    df_yearly = frame.set_index(date_column)
    df_yearly = df_yearly.drop(columns=dimensions, errors="ignore")
    df_yearly = df_yearly.select_dtypes(include=[np.number])
    df_yearly.index = pd.to_datetime(df_yearly.index)
    return df_yearly.sort_index()


def save_absolute_series_cache(df_yearly, cache_file):
    """Save yearly OMZ depth series in NetCDF format."""
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    data = df_yearly.copy()
    data.index = pd.to_datetime(data.index)
    data.index.name = "time"
    data.to_xarray().to_netcdf(cache_file)


def load_or_calculate_absolute_series(target_do):
    """Load an OMZ depth NetCDF cache or calculate and save it when missing."""
    lat_min, lat_max = target_lat_range
    lon_min, lon_max = target_lon_range
    cache_file = cache_dir / (
        f"OMZ{target_do}_Absolute_DepthAvgLogic_TS_"
        f"{start_year}_{end_year}_lat{lat_min}_{lat_max}_"
        f"lon{lon_min}_{lon_max}_samelogic.nc"
    )

    if cache_file.is_file():
        print(f"  Loading absolute-depth NetCDF cache: {cache_file}")
        return read_absolute_series_cache(cache_file)

    print(f"  No NetCDF cache for lat {target_lat_range}, lon {target_lon_range}; calculating.")
    df_yearly = calculate_absolute_series(target_do)
    save_absolute_series_cache(df_yearly, cache_file)
    print(f"  Saved absolute-depth NetCDF cache: {cache_file}")
    return df_yearly
# Statistics
stats_data = {}
for threshold in thresholds:
    print(f"\nProcessing OMZ{threshold} absolute upper-boundary depth")
    df = load_or_calculate_absolute_series(threshold)
    mean = df.mean(axis=1, skipna=True)
    std = df.std(axis=1, skipna=True)
    count = df.count(axis=1)
    valid = mean.notna()
    mean, std, count = mean.loc[valid], std.loc[valid], count.loc[valid]

    regression = stats.linregress(mean.index.year.to_numpy(), mean.to_numpy())
    mk_result = mk.original_test(mean.to_numpy())
    slope_ci = regression.stderr * t.ppf(0.975, df=len(mean) - 2)
    stats_data[threshold] = {
        "df": df,
        "mean": mean,
        "ci95": 1.96 * std / np.sqrt(count),
        "slope": regression.slope,
        "intercept": regression.intercept,
        "slope_ci": slope_ci,
        "mk_pvalue": float(mk_result.p),
    }

# Diagnostic output: period means and between-product standard deviations
print("\nAbsolute upper-boundary depth period means and between-product SD (m):")
for threshold in thresholds:
    data = stats_data[threshold]
    product_df = data["df"]
    ensemble_mean = data["mean"]
    early_mask = ensemble_mean.index.year.isin(range(1980, 1986))
    late_mask = ensemble_mean.index.year.isin(range(2020, 2026))

    print(f"\nOMZ{threshold}:")
    early_product_means = product_df.loc[early_mask].mean(axis=0, skipna=True).dropna()
    late_product_means = product_df.loc[late_mask].mean(axis=0, skipna=True).dropna()
    print("  Product-specific period means:")
    for product in product_df.columns:
        product_early = early_product_means.get(product, np.nan)
        product_late = late_product_means.get(product, np.nan)
        print(
            f"    {product:<8} 1980-1985 = {product_early:.1f} m; "
            f"2020-2025 = {product_late:.1f} m; "
            f"difference = {product_late - product_early:.1f} m"
        )

    ensemble_early = ensemble_mean.loc[early_mask].mean()
    ensemble_late = ensemble_mean.loc[late_mask].mean()
    print(
        f"  Ensemble time-series mean 1980-1985 = {ensemble_early:.1f} m; "
        f"2020-2025 = {ensemble_late:.1f} m; "
        f"difference = {ensemble_late - ensemble_early:.1f} m"
    )
    print(
        f"  Between-product mean ± SD 1980-1985 = {early_product_means.mean():.1f} ± "
        f"{early_product_means.std(ddof=1):.1f} m (n={len(early_product_means)}); "
        f"2020-2025 = {late_product_means.mean():.1f} ± "
        f"{late_product_means.std(ddof=1):.1f} m (n={len(late_product_means)})"
    )

# Figures
print("\nRendering absolute-depth time series")
plt.rcParams.update({"font.size": 14, "font.family": "serif"})

for threshold in thresholds:
    fig, ax = plt.subplots(figsize=(10, 6.5))
    theme = color_themes[threshold]
    data = stats_data[threshold]
    df = data["df"]
    mean = data["mean"]

    for product in product_styles:
        if product not in df:
            continue
        style = product_styles[product]
        ax.plot(
            df.index,
            df[product],
            color=product_color,
            linewidth=2,
            linestyle=style["linestyle"],
            marker=style["marker"],
            markersize=8.5,
            markerfacecolor="white",
            markeredgecolor=product_color,
            markeredgewidth=0.8,
            alpha=0.55,
            markevery=1,
            zorder=1,
        )

    ax.fill_between(
        mean.index,
        (mean - data["ci95"]).to_numpy(),
        (mean + data["ci95"]).to_numpy(),
        color=theme["shade"],
        alpha=0.22,
        edgecolor="none",
        zorder=2,
    )
    ax.plot(
        mean.index,
        mean,
        color=theme["main"],
        linewidth=2,
        marker="o",
        markersize=8.5,
        markevery=1,
        zorder=3,
    )

    trend_y = data["slope"] * mean.index.year.to_numpy() + data["intercept"]
    ax.plot(
        mean.index,
        trend_y,
        color=theme["trend"],
        linewidth=3.5,
        linestyle="-",
        zorder=4,
    )

    all_values = df.to_numpy(dtype=float)
    y_min, y_max = np.nanmin(all_values), np.nanmax(all_values)
    padding = max((y_max - y_min) * 0.08, 5.0)
    ax.set_ylim(y_min - padding, y_max + padding)
    ax.invert_yaxis()
    ax.set_xlim(
        pd.to_datetime(f"{start_year}-01-01"),
        pd.to_datetime(f"{end_year}-12-31"),
    )
    ax.set_title(
        f"{'c' if threshold == 60 else 'd'} | OMZ{threshold} Upper Boundary Absolute Depth",
        fontsize=16,
        loc="left",
        pad=15,
        fontweight="bold",
        color=letter_color,
    )
    ax.set_ylabel("Absolute Depth (m)", fontweight="bold", color=letter_color)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(axis="both", which="major", labelsize=13, labelcolor=letter_color)
    ax.tick_params(top=False, right=False, which="both", width=1.5)
    ax.spines["left"].set_linewidth(1.5)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    save_path = os.path.join(
        save_img_dir,
        f"{'c' if threshold == 60 else 'd'}_OMZ{threshold}_UpperDepth_Absolute_Timeseries{file_suffix}.svg",
    )
    fig.savefig(save_path, format="svg", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"  Saved: {save_path}")

# Save a common legend for the two independently rendered panels.
def significance_stars(p_value):
    """Return conventional significance stars for a Mann–Kendall p-value."""
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""

legend_handles = []
for threshold in thresholds:
    theme = color_themes[threshold]
    trend_decade = stats_data[threshold]["slope"] * 10
    trend_ci_decade = stats_data[threshold]["slope_ci"] * 10
    mk_pvalue = stats_data[threshold]["mk_pvalue"]
    stars = significance_stars(mk_pvalue)
    legend_handles.extend(
        [
            Line2D(
                [0],
                [0],
                color=theme["main"],
                lw=2.8,
                marker="o",
                markersize=5,
                label=f"OMZ{threshold} Ensemble Mean",
            ),
            Line2D(
                [0],
                [0],
                color=theme["trend"],
                lw=2.2,
                ls="--",
                label=(
                    f"OMZ{threshold} Trend ({trend_decade:.2f} $\\pm$ "
                    f"{trend_ci_decade:.2f} m dec$^{{-1}}$){stars}"
                ),
            ),
        ]
    )

for product, style in product_styles.items():
    legend_handles.append(
        Line2D(
            [0],
            [0],
            color=product_color,
            lw=0.9,
            ls=style["linestyle"],
            marker=style["marker"],
            markerfacecolor="white",
            markeredgecolor=product_color,
            markersize=6,
            label=product,
        )
    )

fig_legend, ax_legend = plt.subplots(figsize=(16, 2))
ax_legend.axis("off")
legend = ax_legend.legend(
    handles=legend_handles,
    loc="center",
    frameon=False,
    fontsize=12,
    ncol=6,
)
plt.setp(legend.get_texts(), color=letter_color)

legend_path = os.path.join(
    save_img_dir, f"cd_Legend_OMZ20_and_OMZ60_Absolute_AllProducts{file_suffix}.svg"
)
fig_legend.savefig(legend_path, format="svg", bbox_inches="tight", dpi=600)
plt.close(fig_legend)
print(f"  Saved: {legend_path}")