"""Plot normalized monthly CPUE distributions for three tuna species."""

from pathlib import Path

import cmocean
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, MultipleLocator

PROJECT_ROOT = Path(__file__).resolve().parents[4]
INPUT_FILE = PROJECT_ROOT / "data" / "raw" / "biology" / "PublicPSTunaSetType.csv"
FIGURE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig6"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

LETTER_COLOR = "black"
no_letters = str(LETTER_COLOR).lower() in {"none", "transparent", "white"}
FILE_SUFFIX = "_no_letters" if no_letters else ""
SPECIES = {
    "BET": "Bigeye",
    "SKJ": "Skipjack",
    "YFT": "Yellowfin",
}

if not INPUT_FILE.is_file():
    raise FileNotFoundError(f"Tuna CPUE source file not found: {INPUT_FILE}")

data = pd.read_csv(INPUT_FILE)
within_region = data["LatC1"].between(-20, 20) & (data["Year"] >= 1980)
regional_data = data.loc[within_region].copy()
regional_data["Date"] = pd.to_datetime(
    regional_data[["Year", "Month"]].assign(DAY=1)
)
regional_data["LonC1_Grid"] = np.round(regional_data["LonC1"])

date_start = regional_data["Date"].min()
date_end = regional_data["Date"].max()
if pd.isna(date_start) or pd.isna(date_end):
    raise ValueError(f"No records remain after filtering {INPUT_FILE}")

fig, axes = plt.subplots(1, 3, figsize=(24, 14), sharey=True)
plt.subplots_adjust(wspace=0.2)
colorbar_mappable = None

for axis, (species, species_name) in zip(axes, SPECIES.items()):
    print(f"Processing {species_name} ({species})")

    grouped = (
        regional_data.groupby(["Date", "LonC1_Grid"])[[species, "NumSets"]]
        .sum()
        .reset_index()
    )
    grouped = grouped.loc[grouped["NumSets"] > 0].copy()
    grouped["CPUE"] = grouped[species] / grouped["NumSets"]
    if grouped.empty or grouped["CPUE"].sum() == 0:
        raise ValueError(f"No valid CPUE observations for {species}")

    matrix = grouped.pivot_table(
        index="Date",
        columns="LonC1_Grid",
        values="CPUE",
    )
    longitudes = np.sort(grouped["LonC1_Grid"].unique())
    lon_step = np.min(np.diff(longitudes)) if len(longitudes) > 1 else 1.0
    lon_step = lon_step or 1.0

    full_dates = pd.date_range(date_start, date_end, freq="MS")
    full_longitudes = np.arange(
        grouped["LonC1_Grid"].min(),
        grouped["LonC1_Grid"].max() + lon_step,
        lon_step,
    )
    matrix = matrix.reindex(index=full_dates, columns=full_longitudes).fillna(0)

    smoothed_values = ndimage.gaussian_filter(
        matrix.values,
        sigma=(18, 2),
        mode="reflect",
    )
    smoothed = pd.DataFrame(
        smoothed_values,
        index=matrix.index,
        columns=matrix.columns,
    )

    row_min = smoothed.min(axis=1)
    row_range = (smoothed.max(axis=1) - row_min).replace(0, 1)
    normalized = smoothed.subtract(row_min, axis=0).divide(row_range, axis=0)

    x_mesh, y_mesh = np.meshgrid(normalized.columns, normalized.index)
    cmap_samples = cmocean.cm.algae(np.linspace(0, 0.7, 256))
    cmap = LinearSegmentedColormap.from_list("algae_half", cmap_samples)
    filled = axis.contourf(
        x_mesh,
        y_mesh,
        normalized.values,
        levels=np.linspace(0, 1, 11),
        cmap=cmap,
        alpha=0.85,
    )
    if colorbar_mappable is None:
        colorbar_mappable = filled

    contour = axis.contour(
        x_mesh,
        y_mesh,
        normalized.values,
        levels=[0.2, 0.4, 0.6, 0.8],
        colors="black",
        linewidths=np.linspace(0.8, 2.5, 4),
        alpha=0.7,
        zorder=5,
    )
    axis.clabel(contour, inline=True, fontsize=30, fmt="%.1f", colors="black")

    axis.set_title(
        f"{species_name} ({species})",
        fontsize=24,
        fontweight="bold",
        pad=15,
        color=LETTER_COLOR,
    )
    axis.set_xlabel("Longitude", fontsize=20, fontweight="bold", color=LETTER_COLOR)
    axis.xaxis.set_major_locator(MultipleLocator(15))
    axis.xaxis.set_major_formatter(
        FuncFormatter(lambda value, position: f"{abs(int(value))}°W")
    )
    axis.grid(False)

    if axis is axes[0]:
        axis.set_ylabel("Year", fontsize=20, fontweight="bold", color=LETTER_COLOR)
        axis.yaxis.set_major_locator(mdates.YearLocator(5))
        axis.yaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axis.invert_yaxis()
        axis.tick_params(
            axis="both",
            which="major",
            labelsize=20,
            labelcolor=LETTER_COLOR,
        )
    else:
        axis.tick_params(axis="x", which="major", labelsize=20, labelcolor=LETTER_COLOR)
        axis.tick_params(axis="y", which="both", left=False, right=False)

colorbar_axis = fig.add_axes([0.915, 0.15, 0.012, 0.7])
colorbar = fig.colorbar(colorbar_mappable, cax=colorbar_axis)
colorbar.set_label(
    "Relative CPUE (Normalized)",
    fontsize=20,
    fontweight="bold",
    labelpad=15,
    color=LETTER_COLOR,
)
colorbar.ax.tick_params(labelsize=20, labelcolor=LETTER_COLOR, color="black")

figure_path = FIGURE_DIR / f"Relative_CPUE_distribution{FILE_SUFFIX}.svg"
fig.savefig(figure_path, dpi=600, format="svg", bbox_inches="tight")
plt.show()
print(f"Saved relative CPUE distribution: {figure_path}")