"""Plot masked-region SHAP contributions and unexplained residuals."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

plt.rcParams["font.family"] = "serif"

letter_color = "black"
no_letters = str(letter_color).lower() in {"none", "transparent"}
file_suffix = "_no_letters" if no_letters else ""
plt.rcParams["text.color"] = letter_color
plt.rcParams["axes.labelcolor"] = letter_color
plt.rcParams["axes.titlecolor"] = letter_color
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig3"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig3"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

NC_FILE = PROCESSED_DIR / "SHAP_Trend_3D_Spatial_Grids.nc"
DO_THRESHOLD_YR = -0.5

print(f"Loading SHAP data: {NC_FILE}")
if not NC_FILE.is_file():
    raise FileNotFoundError(f"SHAP intermediate file not found: {NC_FILE}")

required_variables = {"DO_Trend_True", "shap_rho", "shap_n", "shap_p", "Residuals"}
with xr.open_dataset(NC_FILE) as dataset:
    missing = required_variables.difference(dataset.data_vars)
    if missing:
        raise KeyError(f"Missing variables in {NC_FILE}: {sorted(missing)}")

    masked = dataset.where(dataset["DO_Trend_True"] <= DO_THRESHOLD_YR).load()

rho = masked["shap_rho"].values.ravel()
nitrate = masked["shap_n"].values.ravel()
phosphate = masked["shap_p"].values.ravel()
residual = masked["Residuals"].values.ravel()

valid = (
    np.isfinite(rho)
    & np.isfinite(nitrate)
    & np.isfinite(phosphate)
    & np.isfinite(residual)
)
values = [array[valid] for array in (rho, nitrate, phosphate, residual)]
if not valid.any():
    raise ValueError(f"No valid grid cells remain for DO trend <= {DO_THRESHOLD_YR} per year.")

raw_means = np.array([np.mean(array) for array in values])
raw_stds = np.array([np.std(array) for array in values])
total_abs_influence = np.abs(raw_means).sum()

if total_abs_influence > 0:
    means = raw_means / total_abs_influence * 100
    stds = raw_stds / total_abs_influence * 100
else:
    means = np.zeros(4)
    stds = np.zeros(4)

labels = [
    r"Density ($\rho$)",
    r"Nitrate ($N$)",
    r"Phosphate ($P$)",
    "Residual\n(Unexplained)",
]
colors = ["#B96F68" if value < 0 else "#7FA7A0" for value in means]

fig, ax = plt.subplots(figsize=(8, 7))
ax.set_facecolor("#f8f9fa")
bars = ax.bar(
    labels,
    means,
    yerr=stds,
    color=colors,
    edgecolor="black",
    linewidth=1.2,
    width=0.5,
    alpha=0.85,
    error_kw={"lw": 1.5, "capsize": 5, "capthick": 1.5, "ecolor": "black"},
)

min_with_error = min(mean - std for mean, std in zip(means, stds))
max_with_error = max(mean + std for mean, std in zip(means, stds))
value_range = max_with_error - min_with_error
padding = value_range * 0.2 if value_range else 10
ax.set_ylim(min(0, min_with_error) - padding, max(0, max_with_error) + padding)

for bar, mean, std in zip(bars, means, stds):
    offset = value_range * 0.03
    if mean >= 0:
        vertical_alignment = "bottom"
        y_position = mean + std + offset
    else:
        vertical_alignment = "top"
        y_position = mean - std - offset

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        y_position,
        f"{mean:.1f}%",
        ha="center",
        va=vertical_alignment,
        fontsize=14,
        fontweight="bold",
        color=letter_color,
    )

ax.axhline(0, color="black", linewidth=1.5)
ax.set_ylabel("Relative Influence (%)", fontsize=18, color=letter_color)
ax.set_title(
    fr"Relative SHAP Contributions & Unexplained Residuals"
    fr"\n(Global Base Value, Mask: Trend $\leq$ {DO_THRESHOLD_YR})",
    fontsize=15,
    pad=15,
)
ax.tick_params(axis="both", labelsize=14, color="black", labelcolor=letter_color)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
for spine in ax.spines.values():
    spine.set_linewidth(1.5)

output_file = FIGURE_DIR / (
    f"f_2_SHAP_Relative_Mean_Bar_with_Residual_MaskedCore"
    f"{DO_THRESHOLD_YR}{file_suffix}.svg"
)
fig.savefig(output_file, dpi=600, format="svg", bbox_inches="tight")
plt.close(fig)
print(f"Saved masked-region contribution chart: {output_file}")