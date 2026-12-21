"""Plot reanalysis ensemble ecological-volume time series for three fish thresholds.

Ecological volume is the valid water volume outside the corresponding OMZ:
valid water volume - OMZ volume.  The seven-product ensemble is calculated
from the absolute ecological-volume series.
"""

import glob
from pathlib import Path
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb, to_hex
from scipy.stats import norm, t

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig4"
REANALYSIS_ROOT = RAW_DATA_DIR / "oxygen" / "OMZ" / "update_1960-2025" / "210-290"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "main" / "fig4"
CACHE_DIR = PROCESSED_DIR

REANALYSES = ["Jingwei", "GT-ML", "UW-ML", "GT-OI", "NCEI", "IAP", "UTAS"]
START_YEAR, END_YEAR = 1980, 2025
CONFIDENCE = 0.95
REQUIRE_ALL_MEMBERS = True

# Global text colour. Use "black" to show text or "none" to hide it.
# Tick marks remain visible, and hidden-text figures receive a suffix.
letter_color = "black"  # black or none
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""

# Marker correspondence follows the fish symbols used in the companion figure:
# BET: triangle, YFT: square, SKJ: circle.
THRESHOLD_STYLES = {
    21.8: {"fish": "BET", "panel": "c", "marker": "^", "color": "#D62728"},
    65.3: {"fish": "YFT", "panel": "e", "marker": "o", "color": "#1F77B4"},
    152.3: {"fish": "SKJ", "panel": "g", "marker": "s", "color": "#2CA02C"},
}

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": letter_color,
        "axes.labelcolor": letter_color,
        "axes.titlecolor": letter_color,
        "xtick.color": "black",
        "ytick.color": "black",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
)

def threshold_tag(threshold):
    """Format the oxygen threshold for filenames and variable names."""
    return str(threshold).replace(".0", "").replace(".", "p")

def lighter_color(color, amount=0.48):
    """Blend a line colour toward white for readable uncertainty bars."""
    rgb = np.asarray(to_rgb(color), dtype=float)
    return to_hex(rgb + (1.0 - rgb) * amount)

def mann_kendall_test(values):
    """Return Kendall's tau, two-sided MK p-value, and significance stars."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    if n < 2:
        return np.nan, np.nan, "ns"

    differences = values[np.newaxis, :] - values[:, np.newaxis]
    s = np.sign(np.triu(differences, k=1)).sum()
    _, tie_counts = np.unique(values, return_counts=True)
    tie_term = np.sum(tie_counts * (tie_counts - 1) * (2 * tie_counts + 5))
    variance = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if variance == 0:
        p_value = 1.0
    else:
        continuity = 1.0 if s > 0 else -1.0 if s < 0 else 0.0
        z = (s - continuity) / np.sqrt(variance)
        p_value = 2.0 * norm.sf(abs(z))
    tau = s / (n * (n - 1) / 2.0)
    if p_value < 0.001:
        stars = "***"
    elif p_value < 0.01:
        stars = "**"
    elif p_value < 0.05:
        stars = "*"
    else:
        stars = "ns"
    return tau, p_value, stars

def annual_by_integer_year(da):
    """Return a one-dimensional annual series indexed by integer year."""
    if "year" in da.dims:
        annual = da
        years = np.asarray(annual["year"].values, dtype=int)
    elif "time" in da.dims:
        if da.sizes["time"] == 0:
            raise ValueError("Empty time dimension")
        years = da["time"].dt.year
        annual = da.groupby(years).mean("time", skipna=True)
        year_dim = next(d for d in annual.dims if d not in da.dims or d == "year")
        if year_dim != "year":
            annual = annual.rename({year_dim: "year"})
        years = np.asarray(annual["year"].values, dtype=int)
    else:
        raise ValueError(f"No time/year dimension in {da.dims}")

    return annual.assign_coords(year=years).sortby("year").squeeze(drop=True)

def find_reanalysis_file(name, threshold):
    """Find the matching OMZ volume file and data variable."""
    tag = threshold_tag(threshold)
    threshold_text = f"{threshold:g}"
    patterns = [
        os.path.join(REANALYSIS_ROOT, f"OMZ{tag}", f"{name}_OMZ{tag}_volume_*.nc"),
        os.path.join(
            REANALYSIS_ROOT,
            f"OMZ{tag}",
            f"{name}_OMZ{threshold_text}_volume_*.nc",
        ),
        os.path.join(
            REANALYSIS_ROOT,
            f"OMZ{threshold_text}",
            f"{name}_OMZ{tag}_volume_*.nc",
        ),
        os.path.join(
            REANALYSIS_ROOT,
            f"OMZ{threshold_text}",
            f"{name}_OMZ{threshold_text}_volume_*.nc",
        ),
    ]
    variable = f"omz_volume_{tag}umolkg_m3"
    candidates = sorted({path for pattern in patterns for path in glob.glob(pattern)})

    for path in candidates:
        with xr.open_dataset(path, decode_times=True) as ds:
            if variable in ds.data_vars:
                if "valid_water_volume_m3" not in ds:
                    raise KeyError(f"{path} lacks valid_water_volume_m3")
                return path, variable

    raise FileNotFoundError(
        f"No matching OMZ{threshold:g} volume for {name} under {REANALYSIS_ROOT}"
    )

def load_reanalysis_members(threshold):
    """Load the cached ecological-volume series or calculate it from source products."""
    tag = threshold_tag(threshold)
    cache_file = CACHE_DIR / (
        f"OMZ{tag}_Ecological_Volume_TS_{START_YEAR}_{END_YEAR}_all_products.nc"
    )

    if cache_file.is_file():
        try:
            with xr.open_dataset(cache_file) as cached:
                required = {"ecological_volume_m3", "source_file", "source_variable"}
                if not required.issubset(cached.data_vars):
                    raise ValueError("Missing cached volume or source metadata")
                if cached.attrs.get("threshold_umol_kg") != threshold:
                    raise ValueError("Cached oxygen threshold does not match")
                if list(cached["member"].values) != REANALYSES:
                    raise ValueError("Cached ensemble members do not match")
                if set(cached["ecological_volume_m3"].dims) != {"member", "year"}:
                    raise ValueError("Unexpected ecological-volume dimensions")

                members = cached["ecological_volume_m3"].load()
            print(f"Loaded ecological-volume cache: {cache_file}")
            return members
        except Exception as exc:
            print(f"Could not use ecological-volume cache ({exc}); recalculating: {cache_file}")

    print(f"Calculating OMZ{threshold:g} ecological volumes from source products...")
    members = []
    manifest = []
    for name in REANALYSES:
        path, variable = find_reanalysis_file(name, threshold)
        with xr.open_dataset(path, decode_times=True) as ds:
            omz_volume = annual_by_integer_year(ds[variable])
            valid_volume = annual_by_integer_year(ds["valid_water_volume_m3"])
            ecological_volume = (valid_volume - omz_volume).load()
        members.append(ecological_volume.expand_dims(member=[name]))
        manifest.append(
            {"threshold": threshold, "member": name, "file": path, "variable": variable}
        )

    members = xr.concat(members, dim="member", join="outer")
    members = members.sel(year=slice(START_YEAR, END_YEAR))
    cached = xr.Dataset({"ecological_volume_m3": members})
    cached["ecological_volume_m3"].attrs.update(
        {
            "units": "m3",
            "long_name": "Valid water volume minus OMZ volume",
        }
    )
    cached["source_file"] = ("member", [row["file"] for row in manifest])
    cached["source_variable"] = ("member", [row["variable"] for row in manifest])
    cached.attrs.update(
        {
            "threshold_umol_kg": threshold,
            "start_year": START_YEAR,
            "end_year": END_YEAR,
            "reanalysis_root": str(REANALYSIS_ROOT),
            "description": "Annual absolute ecological volumes before ensemble statistics.",
        }
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached.to_netcdf(cache_file)
    print(f"Saved ecological-volume cache: {cache_file}")
    return members
def ensemble_stats(members):
    """Return absolute ecological volumes, ensemble mean and 95% CI."""
    members = members.sel(year=slice(START_YEAR, END_YEAR))
    absolute_volume = members

    count = absolute_volume.notnull().sum("member")
    mean = absolute_volume.mean("member", skipna=True)
    sd = absolute_volume.std("member", skipna=True, ddof=1)
    dof = count - 1
    critical = xr.apply_ufunc(lambda x: t.ppf((1 + CONFIDENCE) / 2, x), dof)
    half_width = critical * sd / np.sqrt(count)
    lower, upper = mean - half_width, mean + half_width

    if REQUIRE_ALL_MEMBERS:
        complete = count == absolute_volume.sizes["member"]
        mean = mean.where(complete)
        lower = lower.where(complete)
        upper = upper.where(complete)

    return absolute_volume, mean, lower, upper, count

def main():
    """Create the c/e/g ecological-volume time-series panels."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    legend_handles = []
    scale = 1e15  # displayed as 10^6 km^3

    for threshold, style in THRESHOLD_STYLES.items():
        fig, ax = plt.subplots(figsize=(9, 7))
        members = load_reanalysis_members(threshold)
        absolute_volume, mean, lower, upper, count = ensemble_stats(members)

        years = mean.year.values
        mean_scaled = mean.values / scale
        valid = np.isfinite(mean_scaled)
        slope, intercept = np.polyfit(years[valid], mean_scaled[valid], 1)
        trend = slope * years + intercept
        mk_tau, mk_p, mk_stars = mann_kendall_test(mean_scaled[valid])

        # 95% CI is shown as a yearly error bar instead of a continuous band.
        # The uncertainty colour is a lighter version of the ensemble line colour.
        mean_plot = mean_scaled
        lower_plot = lower.values / scale
        upper_plot = upper.values / scale
        yerr = np.vstack((mean_plot - lower_plot, upper_plot - mean_plot))
        ax.errorbar(
            years,
            mean_plot,
            yerr=yerr,
            fmt="none",
            ecolor=lighter_color(style["color"]),
            elinewidth=1.15,
            capsize=3.0,
            capthick=1.0,
            alpha=0.9,
            zorder=2,
        )
        ax.plot(
            years,
            mean_scaled,
            color=style["color"],
            linewidth=2.8,
            marker=style["marker"],
            markersize=12,
            markerfacecolor=style["color"],
            markeredgecolor=style["color"],
            markevery=1,
            zorder=3,
        )
        ax.plot(
            years,
            trend,
            color=style["color"],
            linewidth=2.2,
            linestyle="-",
            zorder=4,
        )

        label = f'{style["fish"]} (O$_2$ < {threshold:g} $\u03bcmol$ kg$^{{-1}}$)'
        legend_handles.extend(
            [
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    lw=2.8,
                    marker=style["marker"],
                    markersize=6,
                    label=label,
                ),
                Line2D(
                    [0],
                    [0],
                    color=style["color"],
                    lw=2.2,
                    ls="-",
                    label=(
                        f'{style["fish"]} trend ({slope * 10:.2f} '
                        f'10$^6$ km$^3$ dec$^{{-1}}$) {mk_stars}'
                    ),
                ),
            ]
        )

        ax.set_xlim(START_YEAR, END_YEAR)
        if threshold == 21.8:
            ax.set_ylim(10.2, 14.5)
        ax.set_xlabel("Year", fontweight="bold")
        ax.set_ylabel(
            "Ecological Volume (10$^6$ km$^3$)",
            fontweight="bold",
        )
        ax.set_title(
            f'{style["fish"]} Ecological Volume '
            f'(O$_2$ < {threshold:g} μmol kg$^{{-1}}$)',
            loc="left",
            pad=15,
            fontweight="bold",
        )
        ax.tick_params(
            axis="both",
            which="major",
            labelsize=13,
            color="black",
            labelcolor=letter_color,
        )
        ax.tick_params(top=False, right=False, which="both",width=3,length=6)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_fontweight("bold")
        # ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        ax.spines["left"].set_linewidth(3)
        ax.spines["bottom"].set_linewidth(3)
        fig.tight_layout()

        tag = threshold_tag(threshold)
        figure_path = os.path.join(
            OUTPUT_DIR,
            f'{style["panel"]}_{style["fish"]}_OMZ{tag}_eco-volume_absolute_timeseries{file_suffix}.svg',
        )
        fig.savefig(figure_path, format="svg", bbox_inches="tight", dpi=600)
        plt.close(fig)
        print("Saved:", figure_path)

        print(
            f'{style["fish"]} | O2 < {threshold:g} umol kg-1 | '
            f'trend = {slope * 10:.6g} 10^6 km3/decade | '
            f'MK tau = {mk_tau:.4f}, p = {mk_p:.4g}, significance = {mk_stars}'
        )

    # Save a common legend separately so the three panels remain uncluttered.
    fig_legend, ax_legend = plt.subplots(figsize=(15, 1.8))
    ax_legend.axis("off")
    legend = ax_legend.legend(
        handles=legend_handles,
        ncol=3,
        loc="center",
        fontsize=11,
        handlelength=2.8,
        columnspacing=1.8,
    )
    ax_legend.text(
        0.99,
        0.08,
        "MK significance: * p < 0.05, ** p < 0.01, *** p < 0.001, ns p ≥ 0.05",
        ha="right",
        va="bottom",
        fontsize=10,
        color=letter_color,
        transform=ax_legend.transAxes,
    )
    plt.setp(legend.get_texts(), color=letter_color)
    legend_path = os.path.join(
        OUTPUT_DIR, f"ceg_Legend_7_eco-OMZ_volume_absolute_timeseries{file_suffix}.svg"
    )
    fig_legend.savefig(legend_path, format="svg", bbox_inches="tight", dpi=600)
    plt.close(fig_legend)

    print("Saved:", legend_path)

if __name__ == "__main__":
    main()
