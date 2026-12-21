
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import AutoMinorLocator
import scipy.stats as stats
from scipy.signal import butter, filtfilt
import pymannkendall as mk
import warnings
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
letter_color = "black"
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""
PLOT_STYLE = 'line'  
LOWPASS_MONTHS = 18
TREND_START_YEAR = '1980-01-01'

plt.rcParams.update({
    'font.size': 14, 'font.family': 'serif', 'svg.fonttype': 'path',
    'text.color': letter_color, 'axes.labelcolor': letter_color,
    'axes.titlecolor': letter_color, 'xtick.color': 'black', 'ytick.color': 'black',
})

PROJECT_ROOT = Path(__file__).resolve().parents[4]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig5"
FIGURE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig5"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

walker_info = [
    {"name": "ERA5", "path": PROCESSED_DATA_DIR / "walker_index_ERA5.csv", "color": "#1f77b4"},
    {"name": "JRA55", "path": PROCESSED_DATA_DIR / "walker_index_JRA55.csv", "color": "#d62728"},
    {"name": "HadSLP2r", "path": PROCESSED_DATA_DIR / "walker_index_hadslp2r.csv", "color": "black"},
]

time_range = ['1965-01-01', '2025-12-31']
def apply_lowpass_filter(series, cutoff_months=18):
    """
    使用 scipy 4阶 Butterworth 低通滤波器去除高频信号。
    """
    s_filled = series.interpolate(method='linear').bfill().ffill()
    b, a = butter(N=4, Wn=2.0 / cutoff_months, btype='low')
    filtered = filtfilt(b, a, s_filled)
    filtered_series = pd.Series(filtered, index=series.index)
    filtered_series[series.isna()] = np.nan
    return filtered_series


def process_series(anomaly_series):
    """Return the deseasonalized series, optionally applying low-pass filtering."""
    if LOWPASS_MONTHS and LOWPASS_MONTHS > 0:
        return apply_lowpass_filter(anomaly_series, cutoff_months=LOWPASS_MONTHS)
    return anomaly_series.copy()
print(f"Loading Walker Index data (low-pass period: {LOWPASS_MONTHS} months, trend start: {TREND_START_YEAR[:4]})...")
results = {}

for info in walker_info:
    name = info['name']
    path = info['path']
    
    if not path.is_file():
        print(f"Missing input, skipping: {path}")
        continue
        
    df = pd.read_csv(path)
    time_col = df.columns[0]
    val_col = 'Walker_Index' if 'Walker_Index' in df.columns else df.columns[1]
    
    df[time_col] = pd.to_datetime(df[time_col])
    df.set_index(time_col, inplace=True)
    ts_series = df.loc[time_range[0]:time_range[1], val_col]
    month_clim = ts_series.groupby(ts_series.index.month).mean()
    ts_anom = ts_series.copy()
    for m in range(1, 13):
        ts_anom[ts_anom.index.month == m] -= month_clim[m]
    ts_smoothed = process_series(ts_anom)
    ts_trend_data = ts_smoothed.loc[TREND_START_YEAR:]
    ts_trend_data_clean = ts_trend_data.dropna()
    
    if len(ts_trend_data_clean) > 2:
        mk_res = mk.original_test(ts_trend_data_clean.values)
        p_val = mk_res.p
        x_num = mdates.date2num(ts_trend_data_clean.index)
        slope, intercept, r_val, _, _ = stats.linregress(x_num, ts_trend_data_clean.values)
        
        trend_time = ts_trend_data_clean.index
        trend_vals = slope * x_num + intercept
    else:
        p_val, trend_time, trend_vals = None, None, None

    results[name] = {
        'time': ts_series.index,
        'smooth': ts_smoothed.values,
        'color': info['color'],
        'trend_time': trend_time,
        'trend_vals': trend_vals,
        'p_val': p_val
    }
    p_display = f"{p_val:.4f}" if p_val is not None else "NaN"
    print(f"  -> [{name}] loaded | post-1980 MK p-value = {p_display}")
print("\nPlotting combined Walker Index time series...")
series_frame = pd.DataFrame({
    name: pd.Series(data["smooth"], index=data["time"])
    for name, data in results.items()
})
ensemble_mean = series_frame.mean(axis=1, skipna=True)
ensemble_std = series_frame.std(axis=1, skipna=True, ddof=1)
ensemble_trend_data = ensemble_mean.loc[TREND_START_YEAR:].dropna()

if len(ensemble_trend_data) > 2:
    ensemble_x_num = mdates.date2num(ensemble_trend_data.index)
    ensemble_slope, ensemble_intercept, ensemble_r, ensemble_p, _ = stats.linregress(
        ensemble_x_num, ensemble_trend_data.values
    )
    ensemble_trend_time = ensemble_trend_data.index
    ensemble_trend_vals = ensemble_slope * ensemble_x_num + ensemble_intercept
    ensemble_trend_std = ensemble_std.reindex(ensemble_trend_time).to_numpy()
else:
    ensemble_slope = ensemble_intercept = ensemble_p = np.nan
    ensemble_trend_time = pd.DatetimeIndex([])
    ensemble_trend_vals = np.array([])
    ensemble_trend_std = np.array([])

fig, ax = plt.subplots(figsize=(14, 6))

for name, data in results.items():
    c = data['color']
    if PLOT_STYLE == 'scatter':
        ax.scatter(data['time'], data['smooth'], color=c, s=15, alpha=0.7, edgecolor='none', label=name)
    else:
        ax.plot(data['time'], data['smooth'], color=c, linewidth=2.5, alpha=1.0, linestyle='-', label=name)
if len(ensemble_trend_time) > 0:
    ax.fill_between(
        ensemble_trend_time,
        ensemble_trend_vals - ensemble_trend_std,
        ensemble_trend_vals + ensemble_trend_std,
        color="#666666",
        alpha=0.18,
        linewidth=0,
        zorder=2,
    )
    ax.plot(
        ensemble_trend_time,
        ensemble_trend_vals,
        color="#333333",
        linewidth=3.2,
        linestyle="--",
        zorder=5,
        label="Ensemble Trend",
    )
ax.axvline(pd.to_datetime("1980-01-01"), color="#555555", linewidth=1.5,
           linestyle="--", zorder=3)
ax.axhline(0, color='gray', linewidth=1.5, linestyle='-', zorder=1)
ax.set_title("Walker Circulation Index Anomaly (1980-2025)", fontsize=18, pad=15)
ax.set_ylabel('Walker Index Anomaly', fontsize=16, fontweight='bold')
if results:
    ax.set_xlim([pd.to_datetime(time_range[0]), pd.to_datetime(time_range[1])])

ax.tick_params(axis='both', which='major', labelsize=14, color='black',
               labelcolor=letter_color, width=3, length=6)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(3)
ax.spines['bottom'].set_linewidth(3)
ax.grid(False)
plt.tight_layout()
save_path = FIGURE_DIR / f"a_Walker_Index_Anomaly_1980-2025{file_suffix}.svg"
plt.savefig(save_path, dpi=600, format='svg', bbox_inches='tight')
print(f"Saved figure: {save_path}")
legend_fig, legend_ax = plt.subplots(figsize=(10, 2))
legend_ax.axis('off')
legend_handles = [
    Line2D([0], [0], color=info['color'], linewidth=4, label=info['name'])
    for info in walker_info if info['name'] in results
]
if np.isfinite(ensemble_slope):
    ensemble_trend_decade = ensemble_slope * 365.2425 * 10.0
    if ensemble_p < 0.001:
        ensemble_p_label = "p < 0.001"
    elif ensemble_p < 0.01:
        ensemble_p_label = "p < 0.01"
    elif ensemble_p < 0.05:
        ensemble_p_label = "p < 0.05"
    else:
        ensemble_p_label = f"p = {ensemble_p:.2f}"
    ensemble_trend_label = (
        f"Ensemble Trend ({ensemble_trend_decade:+.3f} index dec$^{{-1}}$, "
        f"{ensemble_p_label})"
    )
else:
    ensemble_trend_label = "Ensemble Trend"

legend_handles.append(
    Line2D([0], [0], color="#333333", linewidth=3.2, linestyle="--",
           label=ensemble_trend_label)
)
legend = legend_ax.legend(handles=legend_handles, loc='center', ncol=2,
                          frameon=False, fontsize=13, handlelength=2.8)
legend_path = FIGURE_DIR / f"a_Walker_Index_Anomaly_1980-2025_legend{file_suffix}.svg"
legend_fig.savefig(legend_path, dpi=600, format='svg', bbox_inches='tight')
plt.close(legend_fig)
print(f"Saved standalone legend: {legend_path}")