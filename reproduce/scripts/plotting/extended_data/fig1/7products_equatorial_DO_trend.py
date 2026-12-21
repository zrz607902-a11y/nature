"""Plot equatorial oxygen-trend profiles for seven products and their ensemble."""

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "path"
plt.rcParams["pdf.fonttype"] = 42

LETTER_COLOR = "black"
NO_LETTERS = str(LETTER_COLOR).lower() in {"none", "transparent", "white"}
FILE_SUFFIX = "_no_letters" if NO_LETTERS else ""

plt.rcParams["text.color"] = LETTER_COLOR
plt.rcParams["axes.labelcolor"] = LETTER_COLOR
plt.rcParams["axes.titlecolor"] = LETTER_COLOR
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig1"
SAVE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig1"

START_YEAR, END_YEAR = 1980, 2025
DEPTH_RANGE = (0, 500)
FONT_SCALE = 1.8
PRODUCTS = ["Jingwei", "GT-ML", "UW-ML", "IAP", "NCEI", "UTAS", "GT-OI"]

PROFILE = {
    "key": "Equatorial_10",
    "x_name": "lon",
    "x_limits": (130, 290),
    "x_ticks": [150, 180, 210, 240, 270],
    "x_label": "Longitude",
    "x_formatter": FuncFormatter(
        lambda x, pos: (
            "180°" if x == 180
            else f"{int(360 - x)}°W" if x > 180
            else f"{int(x)}°E"
        )
    ),
}

TREND_LEVELS = np.linspace(-5, 5, 41)
DO_CONTOUR_LEVELS = [20, 60, 120]
MIN_SIGNIFICANT_PRODUCTS = 5


def fs(points):
    """Scale figure text and spacing."""
    return points * FONT_SCALE


def cache_path(product):
    """Return a product's processed equatorial-profile file."""
    depth_min, depth_max = DEPTH_RANGE
    filename = (
        f"{product}_{PROFILE['key']}_Profile_"
        f"{depth_min}_{depth_max}m_temp_data.nc"
    )
    return CACHE_DIR / filename


def load_product_cache(path):
    """Load trend, significance, and oxygen fields from one NetCDF file."""
    with xr.open_dataset(path) as dataset:
        missing = {"trend", "sig", "o2"} - set(dataset.data_vars)
        if missing:
            raise ValueError(f"{path} is missing variables: {sorted(missing)}")
        fields = [dataset[name].load() for name in ("trend", "sig", "o2")]

    if PROFILE["x_name"] not in fields[0].coords or "depth" not in fields[0].coords:
        raise ValueError(f"{path} must contain depth and lon coordinates")
    return tuple(
        field.transpose("depth", PROFILE["x_name"]) for field in fields
    )


def draw_panel(ax, title, trend, sig, oxygen, show_ylabel):
    """Draw one product's trend, significance, and oxygen contours."""
    x_name = PROFILE["x_name"]
    x = trend[x_name].values
    depth = trend["depth"].values

    ax.set_facecolor("#f0f0f0")
    ax.set_rasterization_zorder(0)
    filled = ax.contourf(
        x,
        depth,
        trend.values * 10,
        cmap="RdBu_r",
        levels=TREND_LEVELS,
        extend="both",
        zorder=-2,
    )

    significant = np.where(
        np.isfinite(trend.values) & (sig.values == 1), 1.0, np.nan
    )
    ax.contourf(
        x,
        depth,
        significant,
        levels=[0.5, 1.5],
        colors="none",
        hatches=["."],
        zorder=-1,
    )

    try:
        contours = ax.contour(
            x,
            depth,
            oxygen.values,
            levels=DO_CONTOUR_LEVELS,
            colors="cyan",
            linewidths=2,
            alpha=0.9,
        )
        ax.clabel(contours, inline=True, fontsize=20, fmt="%d")
    except (ValueError, TypeError):
        pass

    ax.set_xlim(*PROFILE["x_limits"])
    ax.set_ylim(DEPTH_RANGE[1], DEPTH_RANGE[0])
    ax.set_xticks(PROFILE["x_ticks"])
    ax.xaxis.set_major_formatter(PROFILE["x_formatter"])
    ax.set_yticks(np.arange(0, DEPTH_RANGE[1] + 1, 100))
    ax.tick_params(
        axis="both",
        labelsize=fs(11),
        direction="out",
        length=fs(4),
        pad=fs(4),
        labelcolor=LETTER_COLOR,
    )
    ax.tick_params(axis="y", labelleft=show_ylabel)
    ax.set_title(title, fontsize=fs(13), pad=fs(6), color=LETTER_COLOR)
    return filled


def assert_equal_panel_sizes(axes, tolerance=1e-6):
    """Check that all eight data panels have matching dimensions."""
    boxes = np.array([ax.get_position().bounds for ax in axes.flat])
    same_width = np.allclose(boxes[:, 2], boxes[0, 2], atol=tolerance, rtol=0)
    same_height = np.allclose(boxes[:, 3], boxes[0, 3], atol=tolerance, rtol=0)
    if not (same_width and same_height):
        raise RuntimeError("The 2×4 data panels do not have identical dimensions.")


def main():
    """Load profile caches, calculate the ensemble, and save the figure."""
    if FONT_SCALE <= 0:
        raise ValueError("FONT_SCALE must be greater than 0.")
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    missing = [
        cache_path(product)
        for product in PRODUCTS
        if not cache_path(product).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} of the seven product caches:\n"
            + "\n".join(map(str, missing))
            + f"\nExpected years {START_YEAR}–{END_YEAR} and depths "
            f"{DEPTH_RANGE[0]}–{DEPTH_RANGE[1]} m."
        )

    loaded = [load_product_cache(cache_path(product)) for product in PRODUCTS]
    reference_trend = loaded[0][0]
    aligned = [
        (
            trend.interp(lon=reference_trend.lon, depth=reference_trend.depth),
            sig.interp(lon=reference_trend.lon, depth=reference_trend.depth),
            oxygen.interp(lon=reference_trend.lon, depth=reference_trend.depth),
        )
        for trend, sig, oxygen in loaded
    ]

    trend_stack = xr.concat([item[0] for item in aligned], dim="product")
    sig_stack = xr.concat([item[1] for item in aligned], dim="product")
    oxygen_stack = xr.concat([item[2] for item in aligned], dim="product")
    ensemble_trend = trend_stack.mean(dim="product", skipna=True)
    ensemble_oxygen = oxygen_stack.mean(dim="product", skipna=True)
    ensemble_sig = xr.where(
        ensemble_trend.isnull(),
        np.nan,
        (sig_stack.sum(dim="product", skipna=True) >= MIN_SIGNIFICANT_PRODUCTS).astype(float),
    )

    fig, axes = plt.subplots(
        2, 4, figsize=(22, 12), sharey=True, layout="constrained"
    )
    for row in range(2):
        for col in range(1, 4):
            axes[row, col].sharex(axes[row, 0])

    last_filled = None
    for index, (product, fields) in enumerate(zip(PRODUCTS, aligned)):
        row, col = divmod(index, 4)
        last_filled = draw_panel(
            axes[row, col],
            product,
            *fields,
            show_ylabel=(col == 0),
        )

    row, col = divmod(len(PRODUCTS), 4)
    last_filled = draw_panel(
        axes[row, col],
        "Ensemble",
        ensemble_trend,
        ensemble_sig,
        ensemble_oxygen,
        show_ylabel=False,
    )

    for ax in axes[1, :]:
        ax.set_xlabel(
            PROFILE["x_label"],
            fontsize=fs(12),
            labelpad=fs(5),
            color=LETTER_COLOR,
        )
    axes[0, 0].set_ylabel(
        "Depth (m)", fontsize=fs(12), labelpad=fs(6), color=LETTER_COLOR
    )
    axes[1, 0].set_ylabel(
        "Depth (m)", fontsize=fs(12), labelpad=fs(6), color=LETTER_COLOR
    )

    fig.suptitle(
        "DO trend by product (Equatorial Band)",
        fontsize=fs(18),
        color=LETTER_COLOR,
    )
    colorbar = fig.colorbar(
        last_filled,
        ax=axes,
        location="right",
        shrink=0.92,
        pad=0.035,
        ticks=[-5.00, -3.75, -2.50, -1.25, 0.00, 1.25, 2.5, 3.75, 5.00],
    )
    colorbar.set_label(
        "µmol kg⁻¹ decade⁻¹",
        fontsize=fs(12),
        labelpad=fs(9),
        color=LETTER_COLOR,
    )
    colorbar.ax.tick_params(
        labelsize=fs(11),
        length=fs(4),
        pad=fs(4),
        labelcolor=LETTER_COLOR,
    )

    fig.canvas.draw()
    assert_equal_panel_sizes(axes)

    filename = (
        f"Equatorial_10_EightPanels_DO_trend_{START_YEAR}-{END_YEAR}_"
        f"{DEPTH_RANGE[0]}-{DEPTH_RANGE[1]}m{FILE_SUFFIX}.svg"
    )
    save_path = SAVE_DIR / filename
    fig.savefig(save_path, format="svg", dpi=600, facecolor="white")
    plt.close(fig)
    print(f"Saved equatorial_10 figure: {save_path}")


if __name__ == "__main__":
    main()