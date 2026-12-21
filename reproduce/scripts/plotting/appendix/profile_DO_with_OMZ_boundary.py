"""Plot ensemble dissolved-oxygen sections with OMZ20 and OMZ60 boundaries."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import xarray as xr


def find_project_root():
    """Find the repository root by locating its data and scripts directories."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "data").is_dir() and (parent / "scripts").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate the project root above {script_path}")


PROJECT_ROOT = find_project_root()
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "appendix" / "profile_DO"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "appendix" / "profile_DO"
CACHE_DIR = PROCESSED_DIR
FULL_PERIOD = (1980, 2025)
PERIODS = ((1980, 1985), (2020, 2025))
DEPTH_RANGE = (0, 500)
LATITUDE_SECTION = (-10, 10), (130, 290)  # Mean latitude range and displayed longitude range.
LONGITUDE_SECTION = (-20, 20), (210, 290)  # Displayed latitude range and mean longitude range.
FORCE_RECALCULATE = False  # Set True to rebuild cached sections.
CLIMATOLOGY_FILE = RAW_DATA_DIR / "oxygen" / "DO" / "WOA23" / "woa23_all_o00_01.nc"

DO_DATA_DIR = RAW_DATA_DIR / "oxygen" / "DO" / "update_1960-2025"
PRODUCTS = {
    "Jingwei": (DO_DATA_DIR / "Jingwei_o2map_v1.2_WOD25_ShipArgo_with_correction_5500m_sjtu_jingwei.nc", False),
    "GT-ML": (DO_DATA_DIR / "GTML_o2_g1x1z102_NCEI_EN4C14_I24RF_196501-202512.nc", False),
    "UW-ML": (DO_DATA_DIR / "UWML_WOAdepth_gobai-o2-godip-do-v1.2_fixed_time.nc", False),
    "IAP": (DO_DATA_DIR / "IAP_WOAdepth_oxygen_1960_2025.nc", False),
    "NCEI": (DO_DATA_DIR / "NCEI_w25_o_19652025_yearly_anomaly_NCEI.nc", True),
    "UTAS": (DO_DATA_DIR / "UTAS_o_annual_mean_depth_NCEI_Roach_Bindoff_1965_2025.nc", True),
    "GT-OI": (DO_DATA_DIR / "GTOI_o2anom_g1x1z67_NCEI_Ito22_1965-2025.nc", True),
}

OXYGEN_NAMES = ("o2", "o2anom", "oxygen", "O2", "o_an", "oxy_conc", "o_anom_an")
COLOR_LEVELS = np.arange(0, 321, 10)
COLOR_MAP = "viridis"
BOUNDARY_STYLE = {
    20: {"color": "#e85d3f", "linewidth": 2.3},
    60: {"color": "#43c6d5", "linewidth": 2.3},
}
PERIOD_LINESTYLES = {PERIODS[0]: "--", PERIODS[1]: "-"}
letter_color = "black"  # Set to "none" or "transparent" to hide text.


def text_settings():
    """Return the active text color and filename suffix."""
    color = "none" if str(letter_color).lower() == "transparent" else letter_color
    suffix = "_no_letters" if str(letter_color).lower() in {"white", "none", "transparent"} else ""
    return color, suffix


def standard_coordinates(data):
    """Normalize oxygen-data coordinate names and sort spatial coordinates."""
    rename = {}
    for old, new in (("latitude", "lat"), ("longitude", "lon"),
                     ("lev", "depth"), ("depth_std", "depth"), ("z", "depth")):
        if old in data.dims and new not in data.dims:
            rename[old] = new
    if rename:
        data = data.rename(rename)
    if not {"depth", "lat", "lon"}.issubset(data.dims):
        raise ValueError(f"Missing depth or horizontal coordinate dimensions: {data.dims}")
    return data.assign_coords(lon=data.lon % 360).sortby("lon").sortby("lat").sortby("depth")


def annual_period_mean(data, period, source):
    """Average annual fields over a requested inclusive time period."""
    time_name = next((name for name in ("year", "time") if name in data.dims), None)
    if time_name is None:
        raise ValueError(f"{source}: Time dimension was not found")
    raw = np.asarray(data[time_name].values)
    if np.issubdtype(raw.dtype, np.datetime64):
        years = raw.astype("datetime64[Y]").astype(int) + 1970
    elif np.issubdtype(raw.dtype, np.number):
        years = raw.astype(int)
    else:
        years = np.array([int(value.year) for value in raw])
    indices = np.flatnonzero((years >= period[0]) & (years <= period[1]))
    if len(indices) == 0:
        raise ValueError(f"{source}: {period[0]}-{period[1]} contains no data")
    selected = data.isel({time_name: indices})
    selected = selected.assign_coords({time_name: years[indices]})
    if time_name != "year":
        selected = selected.rename({time_name: "year"})
    annual = selected.groupby("year").mean("year", skipna=True)
    expected = list(range(period[0], period[1] + 1))
    available = annual.year.values.astype(int).tolist()
    if available != expected:
        raise ValueError(f"{source}: available years are {available}; expected {expected}")
    return annual.mean("year", skipna=True)


def load_climatology():
    """Load the WOA23 oxygen climatology used to restore absolute values."""
    if not CLIMATOLOGY_FILE.exists():
        raise FileNotFoundError(f"WOA23 climatology not found: {CLIMATOLOGY_FILE}")
    with xr.open_dataset(CLIMATOLOGY_FILE, decode_times=False) as ds:
        name = "o_an" if "o_an" in ds else "o2"
        clim = standard_coordinates(ds[name])
        for dimension in ("time", "month"):
            if dimension in clim.dims:
                clim = clim.mean(dimension, skipna=True)
        clim = clim.sel(depth=slice(*DEPTH_RANGE), lat=slice(-20, 20),
                        lon=slice(130, 290)).load()
    return clim


def load_product_mean(name, path, anomaly, period, climatology):
    """Load one product and calculate its period-mean absolute oxygen field."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Input product {name} not found: {path}")
    with xr.open_dataset(path) as ds:
        variable = next((key for key in OXYGEN_NAMES if key in ds.data_vars), None)
        if variable is None:
            raise ValueError(f"{name}: Could not identify the oxygen variable; available variables {list(ds.data_vars)}")
        data = standard_coordinates(ds[variable])
        data = data.sel(depth=slice(*DEPTH_RANGE), lat=slice(-20, 20),
                        lon=slice(130, 290))
        mean = annual_period_mean(data, period, name).load()
    if anomaly:
        # Restore absolute oxygen values using the nearest climatology grid cells.
        clim = climatology.sel(depth=mean.depth, lat=mean.lat, lon=mean.lon,
                               method="nearest", tolerance=1.0)
        clim = clim.assign_coords(depth=mean.depth, lat=mean.lat, lon=mean.lon)
        mean = mean + clim
    return mean.transpose("depth", "lat", "lon")


def ensemble_period(period, climatology):
    """Build the equal-weight product ensemble for one period."""
    means = []
    common_grid = None
    for name, (path, anomaly) in PRODUCTS.items():
        print(f"Processing {name}: {period[0]}-{period[1]}")
        mean = load_product_mean(name, path, anomaly, period, climatology)
        if common_grid is None:
            common_grid = mean
        else:
            mean = mean.interp(depth=common_grid.depth, lat=common_grid.lat,
                               lon=common_grid.lon)
        means.append(mean.expand_dims(product=[name]))
    stack = xr.concat(means, dim="product", join="exact")
    ensemble = stack.mean("product", skipna=True)
    ensemble.name = "ensemble_do"
    ensemble.attrs["units"] = "umol/kg"
    return ensemble


def section_cache_path(period):
    """Return the processed cache path for a period."""
    return CACHE_DIR / (
        f"Ensemble_DO_sections_{period[0]}_{period[1]}_"
        f"depth{DEPTH_RANGE[0]}-{DEPTH_RANGE[1]}m.nc"
    )


def load_or_calculate_sections(period, climatology=None):
    """Use the project cache before loading raw source datasets."""
    cache_path = section_cache_path(period)
    expected = {
        "depth_range": str(DEPTH_RANGE),
        "latitude_section": str(LATITUDE_SECTION),
        "longitude_section": str(LONGITUDE_SECTION),
        "products": ",".join(PRODUCTS),
    }

    if not FORCE_RECALCULATE:
        if cache_path.is_file():
            with xr.open_dataset(cache_path) as cached:
                is_compatible = (
                    all(cached.attrs.get(key) == value for key, value in expected.items())
                    and {"latitude_mean_do", "longitude_mean_do"}.issubset(cached.data_vars)
                )
                if not is_compatible:
                    print(f"Cache settings do not match; recalculating: {cache_path}")
                else:
                    print(f"Loaded section cache: {cache_path}")
                    return cached.load()

    if climatology is None:
        climatology = load_climatology()
    ensemble = ensemble_period(period, climatology)
    lat_mean = ensemble.sel(lat=slice(*LATITUDE_SECTION[0])).mean("lat", skipna=True)
    lon_mean = ensemble.sel(lon=slice(*LONGITUDE_SECTION[1])).mean("lon", skipna=True)
    sections = xr.Dataset({
        "latitude_mean_do": lat_mean,
        "longitude_mean_do": lon_mean,
    })
    sections.attrs.update({
        "depth_range": str(DEPTH_RANGE),
        "latitude_section": str(LATITUDE_SECTION),
        "longitude_section": str(LONGITUDE_SECTION),
        "products": ",".join(PRODUCTS),
        "period": f"{period[0]}-{period[1]}",
        "description": "Product-ensemble, spatially averaged oxygen sections for plotting and OMZ contours",
    })
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    sections.to_netcdf(cache_path, engine="scipy")
    print(f"Saved section cache: {cache_path}")
    return sections


def format_lon(value, _position):
    """Format longitude ticks using east and west notation."""
    if np.isclose(value, 180):
        return "180°"
    return f"{int(value)}°E" if value < 180 else f"{int(360 - value)}°W"


def format_lat(value, _position):
    """Format latitude ticks using north and south notation."""
    if np.isclose(value, 0):
        return "0°"
    return f"{abs(int(value))}°{'N' if value > 0 else 'S'}"


def plot_section(sections_by_period, orientation):
    """Plot one ensemble oxygen section with period-specific OMZ contours."""
    text_color, file_suffix = text_settings()
    background_period = FULL_PERIOD
    section_name = "latitude_mean_do" if orientation == "longitude" else "longitude_mean_do"
    horizontal_dim = "lon" if orientation == "longitude" else "lat"
    section = sections_by_period[background_period][section_name]
    if orientation == "longitude":
        horizontal = section.lon.values
        values = section.transpose("depth", "lon").values
        xlim = LATITUDE_SECTION[1]
        xlabel = "Longitude"
        tick_formatter = FuncFormatter(format_lon)
        title = "Latitude-mean DO (10°S-10°N): OMZ boundary comparison"
        # figure_size = (15, 5)
        figure_size = (9, 5)
    else:
        horizontal = section.lat.values
        values = section.transpose("depth", "lat").values
        xlim = LONGITUDE_SECTION[0]
        xlabel = "Latitude"
        tick_formatter = FuncFormatter(format_lat)
        title = "Longitude-mean DO (150°W-70°W): OMZ boundary comparison"
        figure_size = (9, 5)

    fig, ax = plt.subplots(figsize=figure_size)
    ax.set_facecolor("lightgray")
    ax.set_rasterization_zorder(0)
    field = ax.contourf(horizontal, section.depth.values, values,
                        levels=COLOR_LEVELS, cmap=COLOR_MAP, extend="both", zorder=-2)
    for period in PERIODS:
        period_section = sections_by_period[period][section_name]
        period_values = period_section.transpose("depth", horizontal_dim).values
        period_horizontal = period_section[horizontal_dim].values
        for threshold, style in BOUNDARY_STYLE.items():
            if not np.nanmin(period_values) <= threshold <= np.nanmax(period_values):
                print(f"{title}: {period[0]}-{period[1]} has no OMZ{threshold} contour")
                continue
            linestyle = PERIOD_LINESTYLES[period]
            ax.contour(period_horizontal, period_section.depth.values, period_values,
                       levels=[threshold], colors=[style["color"]],
                       linewidths=style["linewidth"], linestyles=linestyle, zorder=3)
    colorbar = fig.colorbar(field, ax=ax, pad=0.025)
    colorbar.set_label(f"DO concentration, {background_period[0]}–{background_period[1]} (μmol/kg)")
    colorbar.ax.tick_params(labelcolor=text_color)
    ax.tick_params(labelcolor=text_color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Depth (m)")
    ax.set_title(title, loc="left")
    ax.set_xlim(*xlim)
    ax.set_ylim(DEPTH_RANGE[1], DEPTH_RANGE[0])
    ax.xaxis.set_major_formatter(tick_formatter)
    ax.xaxis.set_major_locator(MultipleLocator(30 if orientation == "longitude" else 10))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    filename = f"Ensemble_DO_{orientation}_section_OMZ_comparison{file_suffix}.svg"
    output = OUTPUT_DIR / filename
    fig.savefig(output, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def save_shared_legend():
    """Save a standalone legend for OMZ thresholds and periods."""
    text_color, file_suffix = text_settings()
    handles = [
        Line2D([], [], color=style["color"], linewidth=style["linewidth"],
               linestyle=PERIOD_LINESTYLES[period],
               label=f"OMZ{threshold}, {period[0]}–{period[1]}")
        for threshold, style in BOUNDARY_STYLE.items()
        for period in PERIODS
    ]
    fig, ax = plt.subplots(figsize=(9, 1.2))
    ax.axis("off")
    ax.legend(handles=handles, loc="center", ncol=4, frameon=False,
              fontsize=11, handlelength=3, columnspacing=1.5, labelcolor=text_color)
    output = OUTPUT_DIR / f"Legend_OMZ20_OMZ60_period_comparison{file_suffix}.svg"
    fig.savefig(output, format="svg", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved: {output}")


def main():
    """Generate the two section plots and their shared legend."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text_color, _ = text_settings()
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 12,
                         "svg.fonttype": "none", "text.color": text_color,
                         "axes.labelcolor": text_color, "axes.titlecolor": text_color})
    sections_by_period = {
        period: load_or_calculate_sections(period)
        for period in (FULL_PERIOD, *PERIODS)
    }
    plot_section(sections_by_period, "longitude")
    plot_section(sections_by_period, "latitude")
    save_shared_legend()


if __name__ == "__main__":
    main()
