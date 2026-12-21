"""Pacific study area and meridional sections; no input data files required."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER


# Set to "white", "none", or "transparent" for a text-free output variant.
letter_color = "black"

def main():
    text_color = "none" if str(letter_color).lower() == "transparent" else letter_color
    file_suffix = "_no_letters" if str(letter_color).lower() in {"white", "none", "transparent"} else ""
    plt.rcParams.update({
        "font.size": 13,
        "font.family": "sans-serif",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": text_color,
        "axes.labelcolor": text_color,
        "axes.titlecolor": text_color,
    })

    central_lon = 210
    projection = ccrs.PlateCarree(central_longitude=central_lon)
    fig = plt.figure(figsize=(12, 4.6), facecolor="white")
    ax = fig.add_axes([0.07, 0.15, 0.89, 0.73], projection=projection)

    # Use coordinates relative to 210 E to avoid wrapping at the date line.
    # Longitude 120--300 E corresponds to projected x = -90--90 degrees.
    ax.set_extent([-90, 90, -25, 25], crs=projection)
    ax.set_facecolor("white")

    # Study region: 130--290 E, 10 S--10 N. No rectangle border.
    ax.add_patch(Rectangle(
        (130 - central_lon, -10), 290 - 130, 20,
        facecolor="lightskyblue", alpha=0.30,
        edgecolor="none", linewidth=0,
        transform=projection, zorder=1,
    ))

    ax.add_feature(cfeature.LAND.with_scale("110m"),
                   facecolor="lightgray", edgecolor="none", zorder=2)
    ax.coastlines(resolution="110m", color="black", linewidth=0.8, zorder=3)

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=True,
        linewidth=0.5, color="gray", alpha=0.5, linestyle="--", zorder=4,
    )
    gl.top_labels = False
    gl.right_labels = False
    gl.x_inline = False
    gl.y_inline = False
    gl.xlocator = mticker.FixedLocator([-180, -150, -120, -90, -60, 120, 150])
    gl.ylocator = mticker.FixedLocator([-20, -10, 0, 10, 20])
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 12, "color": text_color}
    gl.ylabel_style = {"size": 12, "color": text_color}

    # 125 W = 235 E; 95 W = 265 E. Both sections span 20 S--20 N.
    for lon_east, label in [(235, "125°W"), (265, "95°W")]:
        x = lon_east - central_lon
        ax.plot([x, x], [-20, 20], color="red", linewidth=2.2,
                solid_capstyle="butt", transform=projection, zorder=5)

    ax.set_title("Study region and meridional sections", fontsize=16, color=text_color,
                 loc="left", pad=16)

    project_root = Path(__file__).resolve().parents[4]
    output_dir = project_root / "figures" / "main" / "fig1"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"a_research_region{file_suffix}.svg"
    fig.savefig(output, bbox_inches="tight", facecolor="white")
    print(f"Saved: {output}")
    plt.show()


if __name__ == "__main__":
    main()
