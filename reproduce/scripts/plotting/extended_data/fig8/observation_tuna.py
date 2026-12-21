"""Map gridded tuna CPUE and CPUE-weighted centers for two periods."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
PROJECT_ROOT = Path(__file__).resolve().parents[4]
INPUT = PROJECT_ROOT / "data" / "raw" / "biology" / "PublicPSTunaSetType.csv"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig8"
PERIODS = [(1980, 1985), (2020, 2024)]
SPECIES = {"BET": "Bigeye (BET)", "SKJ": "Skipjack (SKJ)", "YFT": "Yellowfin (YFT)"}
LON_RANGE = (210, 290)  # 150°W–70°W
LAT_RANGE = (-20, 20)
PLOT_LON_RANGE = (LON_RANGE[0] - 0.5, LON_RANGE[1] + 0.5)
PLOT_LAT_RANGE = (LAT_RANGE[0] - 0.5, LAT_RANGE[1] + 0.5)
YEAR_COLUMN, LON_COLUMN, LAT_COLUMN = "Year", "LonC1", "LatC1"
EFFORT_COLUMN = "NumSets"  # fishing effort used to calculate CPUE
CPUE_UNIT = "source catch units per set"
CPUE_CMAP = "Blues"
CPUE_VMAX_PERCENTILE = 98  # shared robust upper color limit; larger values saturate
CPUE_CONTOUR_PERCENTILE = 70  # panel-specific percentile across grid cells with effort
CPUE_CONTOUR_COLOR = "#17324d"
COG_COLOR = "#df1919"
SPECIES_MARKERS = {"BET": "^", "SKJ": "s", "YFT": "o"}
PERIOD_COG_COLORS = ["#08306b", "#8b0000"]  # early dark blue, late dark red
EDGE_COLORS = ["#052049", "#530000"]  # early dark blue, late dark red
FIGSIZE = (16, 6.2)
FONT_TITLE = 17
FONT_PANEL_TITLE = 14
FONT_LABEL = 13
FONT_TICK = 12
letter_color = "black"
CHUNKSIZE = 500_000


def read_records():
    """Read and filter tuna catch records in chunks for the plotted region."""
    required = [YEAR_COLUMN, LON_COLUMN, LAT_COLUMN, EFFORT_COLUMN, *SPECIES]
    source_columns = pd.read_csv(INPUT, nrows=0).columns.tolist()
    missing = [name for name in required if name not in source_columns]
    if missing:
        raise ValueError(
            f"Required columns missing from {INPUT}: {missing}. "
            f"Available columns: {source_columns}"
        )
    counts = {"input_rows": 0, "valid_region_period_rows": 0}
    pieces = []
    for chunk in pd.read_csv(INPUT, usecols=required, chunksize=CHUNKSIZE):
        counts["input_rows"] += len(chunk)
        for name in required:
            chunk[name] = pd.to_numeric(chunk[name], errors="coerce")
        year = chunk[YEAR_COLUMN]
        in_period = np.zeros(len(chunk), dtype=bool)
        for first, last in PERIODS:
            in_period |= year.between(first, last).to_numpy()
        lon = chunk[LON_COLUMN] % 360
        valid = (in_period & np.isfinite(chunk[[YEAR_COLUMN, LON_COLUMN, LAT_COLUMN]]).all(axis=1)
                 & lon.between(*LON_RANGE) & chunk[LAT_COLUMN].between(*LAT_RANGE))
        selected = chunk.loc[valid].copy()
        selected["plot_lon"] = lon.loc[valid]
        counts["valid_region_period_rows"] += len(selected)
        if len(selected):
            pieces.append(selected)
    if not pieces:
        raise ValueError("No records match periods and region. Check columns/ranges.")
    return pd.concat(pieces, ignore_index=True), counts


def catch_weighted_cog(points):
    """Return one year's CPUE-weighted longitude and latitude."""
    weights = points["CPUE"].to_numpy(dtype=float)
    total_cpue = weights.sum()
    if total_cpue == 0:
        return np.nan, np.nan
    return (
        float((points["plot_lon"].to_numpy(dtype=float) * weights).sum() / total_cpue),
        float((points[LAT_COLUMN].to_numpy(dtype=float) * weights).sum() / total_cpue),
    )


def coordinate_edges(values, lower, upper):
    """Return sorted grid centers and regular cell edges inferred from their spacing."""
    centers = np.sort(pd.unique(np.asarray(values, dtype=float)))
    if len(centers) < 2:
        raise ValueError("At least two coordinate centers are needed to infer grid cells.")
    steps = np.diff(centers)
    step = float(np.median(steps[steps > 0]))
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Could not infer a positive grid spacing.")
    edges = np.concatenate(([centers[0] - step / 2], centers + step / 2))
    edges[0] = max(edges[0], lower)
    edges[-1] = min(edges[-1], upper)
    return centers, edges


def main():
    """Create the two-period, three-species CPUE map."""
    text_color = "none" if str(letter_color).lower() == "transparent" else letter_color
    file_suffix = "_no_letters" if str(letter_color).lower() in {"white", "none", "transparent"} else ""
    if len(PERIODS) != 2 or len(SPECIES) != 3:
        raise ValueError("This layout expects two periods and three species.")
    if not (0 <= LON_RANGE[0] < LON_RANGE[1] <= 360):
        raise ValueError("Use ascending longitude bounds in 0–360.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data, audit = read_records()
    panel_cpue = []
    for sp in SPECIES:
        annual = data.groupby([YEAR_COLUMN, LAT_COLUMN, "plot_lon"], as_index=False)[
            [sp, EFFORT_COLUMN]].sum()
        annual = annual.loc[annual[EFFORT_COLUMN] > 0]
        annual["CPUE"] = annual[sp] / annual[EFFORT_COLUMN]
        if len(annual):
            panel_cpue.append(annual["CPUE"].to_numpy())
    all_cpue = np.concatenate(panel_cpue) if panel_cpue else np.array([])
    all_cpue = all_cpue[np.isfinite(all_cpue) & (all_cpue > 0)]
    color_max = (float(np.percentile(all_cpue, CPUE_VMAX_PERCENTILE))
                 if len(all_cpue) else np.nan)
    if not np.isfinite(color_max) or color_max <= 0:
        raise ValueError("Could not determine a positive CPUE color scale.")
    color_norm = plt.Normalize(vmin=0, vmax=color_max, clip=True)
    cpue_cmap = plt.get_cmap(CPUE_CMAP)
    lon_centers, lon_edges = coordinate_edges(data["plot_lon"], *LON_RANGE)
    lat_centers, lat_edges = coordinate_edges(data[LAT_COLUMN], *LAT_RANGE)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": FONT_LABEL, "svg.fonttype": "none",
                         "text.color": text_color, "axes.labelcolor": text_color,
                         "axes.titlecolor": text_color})
    projection = ccrs.PlateCarree(central_longitude=180)
    geographic = ccrs.PlateCarree()
    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE,
                             subplot_kw={"projection": projection}, squeeze=False)
    fig.subplots_adjust(left=.065, right=.99, bottom=.10, top=.86, wspace=.15, hspace=.35)
    summaries = []
    for row, (first, last) in enumerate(PERIODS):
        period = data.loc[data[YEAR_COLUMN].between(first, last)]
        for col, (sp, label) in enumerate(SPECIES.items()):
            ax = axes[row, col]
            cog_data = period.groupby([YEAR_COLUMN, LAT_COLUMN, "plot_lon"], as_index=False)[
                [sp, EFFORT_COLUMN]].sum()
            cog_data = cog_data[cog_data[EFFORT_COLUMN] > 0].copy()
            cog_data["CPUE"] = cog_data[sp] / cog_data[EFFORT_COLUMN]
            annual_cog_rows = []
            for year, year_data in cog_data.groupby(YEAR_COLUMN):
                year_lon, year_lat = catch_weighted_cog(year_data)
                annual_cog_rows.append({YEAR_COLUMN: year, "LonG": year_lon, "LatG": year_lat})
            annual_cogs = pd.DataFrame(annual_cog_rows, columns=[YEAR_COLUMN, "LonG", "LatG"])
            annual_cogs = annual_cogs.dropna(subset=["LonG", "LatG"])
            points = (cog_data.groupby([LAT_COLUMN, "plot_lon"], as_index=False)
                      .agg(CPUE=("CPUE", "mean"), years_with_effort=("CPUE", "count")))
            has_cog = not annual_cogs.empty
            ax.set_extent([*PLOT_LON_RANGE, *PLOT_LAT_RANGE], crs=geographic)
            ax.set_facecolor("white")
            ax.add_feature(cfeature.LAND.with_scale("110m"), facecolor="#e0e0e0", zorder=1)
            ax.coastlines(resolution="110m", linewidth=.5, color="0.3", zorder=2)
            cpue_grid = points.pivot(index=LAT_COLUMN, columns="plot_lon", values="CPUE")
            cpue_grid = cpue_grid.reindex(index=lat_centers, columns=lon_centers)
            grid_values = cpue_grid.to_numpy(dtype=float)
            cpue_mesh = ax.pcolormesh(
                lon_edges, lat_edges, grid_values, cmap=cpue_cmap,
                norm=color_norm, shading="flat", transform=geographic,
                rasterized=True, zorder=3)
            finite_cpue = grid_values[np.isfinite(grid_values)]
            cpue_p70 = (float(np.percentile(finite_cpue, CPUE_CONTOUR_PERCENTILE))
                        if len(finite_cpue) else np.nan)
            if has_cog:
                cog_lon = float(annual_cogs["LonG"].mean())
                cog_lat = float(annual_cogs["LatG"].mean())
                ax.scatter([cog_lon], [cog_lat], s=140, marker=SPECIES_MARKERS[sp],
                           color=PERIOD_COG_COLORS[row], edgecolor=EDGE_COLORS[row], linewidths=0.8,
                           transform=geographic, zorder=6, alpha=0.95)
                lon_w = 360.0 - cog_lon if cog_lon > 180 else -cog_lon
                lon_label = f"{abs(lon_w):.1f}°{'W' if lon_w > 0 else 'E'}"
                lat_label = f"{abs(cog_lat):.1f}°{'N' if cog_lat >= 0 else 'S'}"
                summary_cog = dict(cog_longitude=lon_label, cog_latitude=lat_label,
                                   cog_lon_west_positive=lon_w, cog_lat=cog_lat)
            else:
                summary_cog = dict(cog_longitude="", cog_latitude="",
                                   cog_lon_west_positive=np.nan, cog_lat=np.nan)
            xticks = np.arange(np.ceil(LON_RANGE[0]/30)*30, LON_RANGE[1]+.01, 30)
            yticks = np.arange(np.ceil(LAT_RANGE[0]/10)*10, LAT_RANGE[1]+.01, 10)
            ax.set_xticks(xticks, crs=geographic)
            ax.set_yticks(yticks, crs=geographic)
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
            ax.tick_params(labelsize=FONT_TICK, length=3, labelcolor=text_color)
            ax.gridlines(xlocs=np.arange(150, 291, 30), ylocs=[], linewidth=.4, color="0.7", alpha=.5)
            ax.set_title(f"{label} | {first}–{last}", fontsize=FONT_PANEL_TITLE, pad=10)
            ax.text(.02, .96, chr(97+row*3+col), transform=ax.transAxes,
                    fontsize=15, weight="bold", va="top")
            if col == 0:
                ax.set_ylabel("Latitude", fontsize=FONT_LABEL)
            if row == 1:
                ax.set_xlabel("Longitude", fontsize=FONT_LABEL)
            years_present = sorted(cog_data[YEAR_COLUMN].astype(int).unique().tolist())
            summary = dict(species=sp, period_start=first, period_end=last,
                           total_period_rows=len(period), grid_cells=len(points),
                           mean_grid_cpue=float(points["CPUE"].mean()) if len(points) else np.nan,
                           cpue_p70=cpue_p70,
                           cpue_p70_percentile=CPUE_CONTOUR_PERCENTILE,
                           years_present=years_present,
                           cog_weight_sum=float(cog_data["CPUE"].sum()),
                           **summary_cog,
                           missing_years=sorted(set(range(first, last+1))-set(years_present)))
            summaries.append(summary)
            if not len(points):
                ax.text(.5, .5, "No cells with positive fishing effort", ha="center", transform=ax.transAxes)
            cog_text = f"CPUE COG=({lon_label}, {lat_label})" if has_cog else "CPUE COG=n/a"
            p70_text = f"P70 CPUE={cpue_p70:.4g}" if np.isfinite(cpue_p70) else "P70 contour=n/a"
            print(f"{label}, {first}-{last}: {len(points):,} grid cells with effort; "
                  f"years={years_present}; {p70_text}; {cog_text}")
    fig.suptitle("Tuna CPUE and COG",
                 fontsize=FONT_TITLE, y=.98)
    colorbar = fig.colorbar(cpue_mesh, ax=axes, orientation="vertical",
                            fraction=.018, pad=.015, shrink=.88)
    colorbar.set_label(
        f"CPUE",
        fontsize=FONT_LABEL)
    colorbar.ax.tick_params(labelsize=FONT_TICK, labelcolor=text_color)
    fig.canvas.draw()
    fig.savefig(OUTPUT_DIR / f"tuna_gridded_cpue_2x3{file_suffix}.svg", format="svg", dpi=400,
                bbox_inches="tight", pad_inches=.08)
    plt.close(fig)
    print(f"Saved to {OUTPUT_DIR}/tuna_gridded_cpue_2x3{file_suffix}.svg")


if __name__ == "__main__":
    main()