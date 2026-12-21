"""Plot the fig. 3e comparison of Linear Regression and XGBoost R²."""

import warnings
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")
plt.rcParams["font.family"] = "serif"
plt.rcParams["svg.fonttype"] = "none"

letter_color = "black"
no_letters = str(letter_color).lower() in {"none", "transparent", "white"}
file_suffix = "_no_letters" if no_letters else ""

plt.rcParams["text.color"] = letter_color
plt.rcParams["axes.labelcolor"] = letter_color
plt.rcParams["axes.titlecolor"] = letter_color
plt.rcParams["xtick.color"] = "black"
plt.rcParams["ytick.color"] = "black"

PROJECT_ROOT = Path(__file__).resolve().parents[4]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "main" / "fig3"
FIGURE_DIR = PROJECT_ROOT / "figures" / "main" / "fig3"
RESULTS_FILE = PROCESSED_DIR / "Ablation_Study_R2_Results.csv"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

if not RESULTS_FILE.is_file():
    raise FileNotFoundError(f"Ablation-study results not found: {RESULTS_FILE}")

print(f"Loading ablation results: {RESULTS_FILE}")
df_results = pd.read_csv(RESULTS_FILE)

required_columns = {"Model", "Combo_Name", "R2"}
missing_columns = required_columns.difference(df_results.columns)
if missing_columns:
    raise ValueError(f"Missing required columns in {RESULTS_FILE}: {sorted(missing_columns)}")

df_lr = (
    df_results[df_results["Model"] == "Linear Regression"]
    .set_index("Combo_Name")["R2"]
)
df_xgb = (
    df_results[df_results["Model"] == "XGBoost"]
    .set_index("Combo_Name")["R2"]
)
df_plot = pd.DataFrame({"LR": df_lr, "XGB": df_xgb})


def combo_marker(combo):
    """Choose a marker based on the variables in a combination."""
    normalized = str(combo).replace("$", "").replace(r"\rho", "rho").replace("ρ", "rho")
    variables = {part.strip() for part in normalized.split("+")}
    if variables == {"rho"}:
        return "^"
    if variables in ({"N"}, {"P"}, {"N", "P"}):
        return "s"
    return "o"


best_combo = r"$\rho$ + N + P"
if best_combo in df_plot.index:
    print(f"{best_combo}:")
    print(f"  Linear Regression R² = {df_plot.loc[best_combo, 'LR']:.6f}")
    print(f"  XGBoost R² = {df_plot.loc[best_combo, 'XGB']:.6f}")
else:
    print(f"Combination not found in results: {best_combo}")

fig, ax = plt.subplots(figsize=(9, 8))
ax.set_facecolor("white")

lim_min = min(df_plot["LR"].min(), df_plot["XGB"].min()) - 0.05
lim_max = max(df_plot["LR"].max(), df_plot["XGB"].max()) + 0.05
ax.plot(
    [lim_min, lim_max],
    [lim_min, lim_max],
    color="#d3d3d3",
    linestyle="--",
    linewidth=1.2,
    zorder=1,
)

for combo, row in df_plot.iterrows():
    if combo == r"$\rho$ + PC1 + PC2":
        continue

    is_best = combo == best_combo
    marker = "o" if is_best else combo_marker(combo)
    size = 450 if is_best else 200
    color = "#F58989" if is_best else "lightgray"
    ax.scatter(
        row["LR"],
        row["XGB"],
        s=size,
        color=color,
        marker=marker,
        zorder=5 if is_best else 4,
        edgecolors="#555555",
        linewidths=0.8,
    )

    if is_best:
        text_offset, horizontal, vertical = (0, -20), "center", "top"
    elif combo == "N + P":
        text_offset, horizontal, vertical = (15, 0), "left", "center"
    else:
        text_offset, horizontal, vertical = (0, 12), "center", "bottom"

    ax.annotate(
        combo,
        xy=(row["LR"], row["XGB"]),
        xytext=text_offset,
        textcoords="offset points",
        ha=horizontal,
        va=vertical,
        fontsize=12,
        fontweight="bold",
        color=letter_color,
        zorder=6,
    )

ax.set_xlim(lim_min, lim_max)
ax.set_ylim(lim_min, lim_max)
ax.set_xlabel("Linear Regression $R^2$ Score", fontsize=16, fontweight="bold")
ax.set_ylabel("XGBoost $R^2$ Score", fontsize=16, fontweight="bold")
ax.tick_params(axis="both", labelsize=13, color="black", labelcolor=letter_color)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1.5)
ax.spines["bottom"].set_linewidth(1.5)

figure_path = FIGURE_DIR / f"e_R2_XGB_vs_LR_Scatter_Minimalist{file_suffix}.svg"
fig.savefig(figure_path, format="svg", dpi=600, bbox_inches="tight")
plt.close(fig)
print(f"Saved figure: {figure_path}")

legend_handles = [
    Line2D(
        [],
        [],
        marker=marker,
        linestyle="none",
        markersize=11,
        markerfacecolor="lightgray",
        markeredgecolor="#555555",
        markeredgewidth=0.8,
        label=label,
    )
    for marker, label in [
        ("^", "Physical only (ρ)"),
        ("s", "Biochemical only (N, P, N + P)"),
        ("o", "Physical + biochemical"),
    ]
]

legend_fig, legend_ax = plt.subplots(figsize=(6.2, 1.6))
legend_ax.set_axis_off()
legend_ax.legend(
    handles=legend_handles,
    loc="center",
    frameon=False,
    fontsize=12,
    handletextpad=0.8,
    labelspacing=0.9,
    labelcolor=letter_color,
)
legend_path = FIGURE_DIR / f"e_R2_XGB_vs_LR_Shape_Legend{file_suffix}.svg"
legend_fig.savefig(legend_path, format="svg", bbox_inches="tight", pad_inches=0.08)
plt.close(legend_fig)
print(f"Saved marker legend: {legend_path}")