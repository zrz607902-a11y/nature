"""Plot product and ensemble trends in OMZ upper-boundary depth."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress, norm

START_YEAR, END_YEAR = 1980, 2025
LETTER_COLOR = "black"  # Set to "none" to hide text.
FILE_SUFFIX = "_no_letters" if LETTER_COLOR.lower() in {"none", "transparent", "white"} else ""
def find_project_root():
    """Find the repository root by locating its data/processed directory."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "data" / "processed").is_dir():
            return parent
    raise FileNotFoundError(
        f"Could not find a project root containing data/processed above {script_path}"
    )


PROJECT_ROOT = find_project_root()
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig3"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig3"
CACHE_TEMPLATE = "OMZ{threshold}_Absolute_DepthAvgLogic_TS_1980_2025_lat-10_10_lon210_290_samelogic.nc"
PRODUCT_ORDER = ["Jingwei", "GT-ML", "UW-ML", "IAP", "NCEI", "UTAS", "GT-OI"]
THRESHOLD_COLORS = {20: "#d62728", 60: "#1f77b4"}
TREND_COLORS = {20: "#8f0000", 60: "#003f7f"}


def stars(p_value):
    """Return significance stars for a p-value."""
    if p_value < 0.0001:
        return "****"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def mann_kendall_pvalue(values):
    """Calculate a two-sided Mann-Kendall p-value with tie correction."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return np.nan
    differences = values[np.newaxis, :] - values[:, np.newaxis]
    score = np.sign(np.triu(differences, k=1)).sum()
    _, tie_counts = np.unique(values, return_counts=True)
    tie_term = np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))
    variance = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if variance <= 0:
        return 1.0
    correction = 1.0 if score > 0 else -1.0 if score < 0 else 0.0
    z_score = (score - correction) / np.sqrt(variance)
    return float(2 * norm.sf(abs(z_score)))


def load_cache(threshold):
    """Read a precomputed OMZ-depth time series from the processed-data folder."""
    path = PROCESSED_DIR / CACHE_TEMPLATE.format(threshold=threshold)
    if not path.is_file():
        raise FileNotFoundError(f"Required OMZ{threshold} cache not found: {path}")

    with xr.open_dataset(path) as dataset:
        frame = dataset.load().to_dataframe().reset_index()

    product_columns = [product for product in PRODUCT_ORDER if product in frame.columns]
    if not product_columns:
        raise ValueError(f"No expected product columns found in {path}: {list(frame.columns)}")

    date_candidates = ["time", "date", "datetime", "year", "index", "Unnamed: 0"]
    date_column = next((name for name in date_candidates if name in frame.columns), None)
    if date_column is None:
        date_column = next(
            (name for name in frame.columns if name not in product_columns and name != "obs"),
            None,
        )
    if date_column is not None:
        raw_dates = frame[date_column]
    elif "obs" in frame.columns:
        raw_dates = frame["obs"]
    else:
        raise ValueError(f"Could not identify a date or year column in {path}")

    numeric_years = pd.to_numeric(raw_dates, errors="coerce")
    if (numeric_years.notna().all()
            and numeric_years.between(START_YEAR, END_YEAR).all()):
        dates = pd.to_datetime(numeric_years.astype(int).astype(str), format="%Y", errors="coerce")
    else:
        dates = pd.to_datetime(raw_dates, errors="coerce")
    if dates.isna().all():
        raise ValueError(f"Could not parse time values in {path}")

    frame.index = pd.DatetimeIndex(dates, name="time")
    frame = frame.loc[~frame.index.isna(), product_columns]
    frame = frame[(frame.index.year >= START_YEAR) & (frame.index.year <= END_YEAR)]
    if frame.empty:
        raise ValueError(f"No records for {START_YEAR}–{END_YEAR} in {path}")
    return frame.sort_index()


def calculate_trends(frame):
    """Calculate decadal linear trends and Mann-Kendall p-values by product."""
    rows = []
    for product in PRODUCT_ORDER:
        if product not in frame.columns:
            continue
        series = frame[product].dropna()
        if len(series) < 3:
            continue
        fit = linregress(series.index.year.to_numpy(), series.to_numpy())
        rows.append({
            "product": product,
            "trend": fit.slope * 10,
            "p": mann_kendall_pvalue(series.to_numpy()),
        })
    return pd.DataFrame(rows)


def plot_threshold(threshold):
    """Plot product trends and the ensemble-mean trend for one OMZ threshold."""
    frame = load_cache(threshold)
    result = calculate_trends(frame)
    if result.empty:
        raise ValueError(f"No product trends could be calculated for OMZ{threshold}")
    ensemble = frame.mean(axis=1, skipna=True).dropna()
    if len(ensemble) < 3:
        raise ValueError(f"Too few ensemble records to calculate the OMZ{threshold} trend")
    ensemble_fit = linregress(ensemble.index.year.to_numpy(), ensemble.to_numpy())
    ensemble_trend = ensemble_fit.slope * 10
    x_values = np.arange(len(result))
    trends = result["trend"].to_numpy()
    label_offset = max(np.ptp(trends) * 0.01, 0.05)

    fig, ax = plt.subplots(figsize=(7, 6))
    ml_count = sum(product in {"Jingwei", "GT-ML", "UW-ML"} for product in result["product"])
    if ml_count:
        ax.axvspan(-0.5, ml_count - 0.5, facecolor="#3A9D8F", alpha=0.14,
                   edgecolor="#3A9D8F", linewidth=1.5, zorder=0)
    ax.axhline(
        ensemble_trend,
        color=TREND_COLORS[threshold],
        linewidth=2.5,
        label=f"Ensemble trend ({ensemble_trend:.2f} m decade$^{{-1}}$)",
    )
    ax.scatter(x_values, trends, s=125, color=THRESHOLD_COLORS[threshold],
               edgecolor="#333333", linewidth=0.9, zorder=3)
    for x_value, trend, p_value in zip(x_values, trends, result["p"]):
        significance = stars(p_value)
        if significance:
            ax.text(x_value, trend + label_offset, significance, ha="center", va="bottom",
                    fontsize=15, fontweight="bold", color=LETTER_COLOR)

    y_top = ax.get_ylim()[1]
    ax.set_ylim(ax.get_ylim()[0], y_top + 0.1)
    ax.set_xticks(x_values)
    ax.set_xticklabels(result["product"])
    ax.set_xlim(-0.5, len(result) - 0.5)
    ax.set_xlabel("Product", fontweight="bold", color=LETTER_COLOR)
    ax.set_ylabel("Trend (m decade$^{-1}$)", fontweight="bold", color=LETTER_COLOR)
    ax.set_title(f"OMZ{threshold} Upper-Boundary Depth Trends", loc="left", pad=15,
                 fontweight="bold", color=LETTER_COLOR)
    ax.tick_params(axis="both", labelsize=13, labelcolor=LETTER_COLOR, width=3, length=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(3)
    ax.spines["bottom"].set_linewidth(3)
    ax.legend(frameon=False, loc="best", fontsize=11, labelcolor=LETTER_COLOR)
    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if threshold == 20:
        output_path = OUTPUT_DIR / f"a_OMZ{threshold}_UpperDepth_ProductTrends{FILE_SUFFIX}.svg"
    else:
        output_path = OUTPUT_DIR / f"b_OMZ{threshold}_UpperDepth_ProductTrends{FILE_SUFFIX}.svg"
    fig.savefig(output_path, format="svg", bbox_inches="tight", dpi=600)
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    thresholds = (20, 60)
    missing_caches = [
        PROCESSED_DIR / CACHE_TEMPLATE.format(threshold=threshold)
        for threshold in thresholds
        if not (PROCESSED_DIR / CACHE_TEMPLATE.format(threshold=threshold)).is_file()
    ]
    if missing_caches:
        missing_list = "\n".join(str(path) for path in missing_caches)
        raise FileNotFoundError(f"Required processed cache file(s) not found:\n{missing_list}")
    for omz_threshold in thresholds:
        plot_threshold(omz_threshold)