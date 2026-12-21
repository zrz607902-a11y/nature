"""Calculate and plot the EN4 sea-surface temperature trend."""

from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
import matplotlib.pyplot as plt
import numpy as np
import pymannkendall as mk
import xarray as xr


def find_project_root():
    """Find the repository root containing the data and scripts directories."""
    script_path = Path(__file__).resolve()
    for parent in script_path.parents:
        if (parent / "data").is_dir() and (parent / "scripts").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate the project root above {script_path}")


PROJECT_ROOT = find_project_root()
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "EN4" / "depth_std" / "quadratic_yearly"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "appendix" / "SST_trend"
OUTPUT_DIR = PROJECT_ROOT / "figures" / "appendix" / "SST_trend"
CACHE_FILE = PROCESSED_DIR / "EN4_SST_Trend_130_290_cache.nc"
PREVIOUS_CACHE_FILE = PROCESSED_DIR / "EN4_SST_Trend_130_290_cache.nc"

LAT_RANGE = (-20, 20)
LON_RANGE = (130, 290)
YEARS = np.arange(1980, 2026)
SURFACE_DEPTH_LIMIT = 10.0  # Maximum depth accepted as the surface level, in metres.
FALLBACK_TEMP_UNITS = "K"  # Used only when the NetCDF variable has no units attribute.
MIN_YEARS_FOR_TREND = 10

FIGSIZE = (12, 6)
FONT_SIZE = 14
letter_color = "black"
TREND_CMAP = "PRGn"
TREND_LEVELS = np.linspace(-0.2, 0.2, 11)
TREND_TICKS = [-0.2, -0.1, 0.0, 0.1, 0.2]


def symmetric_levels(da, n_levels=11):
    """Create a zero-centered color scale from this field's own units and range."""
    values = np.asarray(da.values, dtype=float)
    finite = np.abs(values[np.isfinite(values)])
    if not len(finite):
        raise ValueError(f"No finite values available for {da.name or 'plot'}.")
    limit = float(np.nanpercentile(finite, 98))
    if not np.isfinite(limit) or limit <= 0:
        limit = float(np.max(finite))
    if limit <= 0:
        limit = 1.0
    return np.linspace(-limit, limit, n_levels)


def normalize_coordinates(ds):
    """Normalize common EN4 coordinate names and longitude convention."""
    rename = {}
    if "lat" not in ds.coords and "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "lon" not in ds.coords and "longitude" in ds.coords:
        rename["longitude"] = "lon"
    if rename:
        ds = ds.rename(rename)
    if "lat" not in ds.coords or "lon" not in ds.coords:
        raise ValueError("Could not identify latitude and longitude coordinates.")
    ds = ds.assign_coords(lon=ds.lon % 360).sortby("lon").sortby("lat")
    return ds


def find_temperature_variable(ds):
    """Identify the temperature variable in an EN4 dataset."""
    for name in ("temperature", "temp"):
        if name in ds.data_vars:
            return name
    candidates = [name for name, da in ds.data_vars.items()
                  if "temp" in name.lower() and "anomal" not in name.lower()
                  and {"lat", "lon"}.issubset(da.dims)]
    if not candidates:
        raise ValueError(f"No temperature-like data variable found: {list(ds.data_vars)}")
    return candidates[0]


def surface_temperature(ds):
    """Extract the shallowest available temperature level in degrees Celsius."""
    depth_name = next((name for name in ("depth", "depth_std", "lev")
                       if name in ds.dims or name in ds.coords), None)
    if depth_name is None:
        raise ValueError("Could not identify the vertical depth coordinate.")

    depth = np.asarray(ds[depth_name].values, dtype=float)
    if depth.ndim != 1 or not np.isfinite(depth).any():
        raise ValueError(f"Depth coordinate {depth_name!r} is not a finite 1D coordinate.")
    shallow_index = int(np.nanargmin(np.abs(depth)))
    shallow_depth = float(depth[shallow_index])
    if abs(shallow_depth) > SURFACE_DEPTH_LIMIT:
        raise ValueError(
            f"Shallowest level is {shallow_depth:g} m, deeper than the configured "
            f"surface limit of {SURFACE_DEPTH_LIMIT:g} m."
        )

    temp_name = find_temperature_variable(ds)
    da = ds[temp_name].isel({depth_name: shallow_index})
    da = da.sel(lat=slice(*LAT_RANGE), lon=slice(*LON_RANGE))

    units = (str(da.attrs.get("units", "")).strip().lower()
             .replace(" ", "").replace("_", ""))
    if units in {"k", "kelvin", "degreesk", "degreek"}:
        da = da - 273.15
    elif units in {"c", "degc", "degreesc", "degreec", "degreecelsius",
                   "degreescelsius", "celsius", "°c"}:
        pass
    elif not units:
        if FALLBACK_TEMP_UNITS.upper() == "K":
            da = da - 273.15
        elif FALLBACK_TEMP_UNITS.upper() not in {"C", "DEGC", "CELSIUS"}:
            raise ValueError("FALLBACK_TEMP_UNITS must be K or C.")
        warnings.warn(
            f"{temp_name} has no units attribute; assuming {FALLBACK_TEMP_UNITS}.",
            RuntimeWarning,
        )
    else:
        raise ValueError(f"Unsupported temperature units {da.attrs['units']!r}.")

    if "time" in da.dims:
        da = da.mean(dim="time", skipna=True)
    return da.load(), shallow_depth, temp_name


def mk_slope_and_significance(data, year_values):
    """Calculate a decadal linear slope and Mann-Kendall significance flag."""
    valid = np.isfinite(data)
    if valid.sum() < MIN_YEARS_FOR_TREND:
        return np.nan, np.nan
    values = data[valid]
    years = year_values[valid]
    try:
        result = mk.original_test(values)
        slope_per_year = np.polyfit(years, values, 1)[0]
        return slope_per_year * 10.0, float(result.p < 0.05)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return np.nan, np.nan


def calculate_fields():
    """Load a cached SST trend or calculate it from annual EN4 source files."""
    for cache_path in (CACHE_FILE, PREVIOUS_CACHE_FILE):
        if not cache_path.is_file():
            continue
        with xr.open_dataset(cache_path) as cached:
            if {"sst_trend", "sst_trend_significant"}.issubset(cached.data_vars):
                result = cached[["sst_trend", "sst_trend_significant"]].load()
                print(f"Loaded SST trend cache: {cache_path}")
                if cache_path != CACHE_FILE:
                    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                    result.to_netcdf(CACHE_FILE)
                    print(f"Saved trend-only cache: {CACHE_FILE}")
                return result
        print(f"Trend cache is incompatible; recalculating: {cache_path}")

    annual_fields = []
    depths = []
    missing_years = []
    for year in YEARS:
        file_path = DATA_DIR / f"quadratic_{year}.nc"
        if not file_path.is_file():
            missing_years.append(int(year))
            continue
        try:
            with xr.open_dataset(file_path) as source:
                ds = normalize_coordinates(source)
                da, depth, variable = surface_temperature(ds)
            da = da.expand_dims(year=[int(year)])
            annual_fields.append(da)
            depths.append(depth)
            print(f"Loaded {year}: {variable}, surface level={depth:g} m")
        except Exception as exc:
            warnings.warn(f"Skipping {year} after read/extraction failure: {exc}")

    if not annual_fields:
        raise RuntimeError(f"No annual SST fields were read from {DATA_DIR}.")
    if missing_years:
        print(f"Missing source files for years: {missing_years}")

    sst = xr.concat(annual_fields, dim="year", join="exact").sortby("year")
    years = sst.year.values.astype(float)
    trend_results = np.apply_along_axis(
        lambda series: mk_slope_and_significance(series, years),
        axis=0,
        arr=sst.values,
    )
    trend = xr.DataArray(
        trend_results[0],
        coords={"lat": sst.lat, "lon": sst.lon},
        dims=("lat", "lon"),
        name="sst_trend",
        attrs={
            "units": "degrees C per decade",
            "surface_depth_m": float(np.median(depths)),
            "period": f"{int(years.min())}-{int(years.max())}",
        },
    )
    trend_sig = xr.DataArray(
        trend_results[1] == 1,
        coords={"lat": sst.lat, "lon": sst.lon},
        dims=("lat", "lon"),
        name="sst_trend_significant",
    ).where(np.isfinite(trend))
    result = xr.Dataset({"sst_trend": trend, "sst_trend_significant": trend_sig})
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    result.to_netcdf(CACHE_FILE)
    print(f"Saved SST trend cache: {CACHE_FILE}")
    return result


def setup_map_axes(ax, text_color):
    """Set map extent, coastlines, and geographic axis labels."""
    geographic = ccrs.PlateCarree()
    ax.set_extent([*LON_RANGE, *LAT_RANGE], crs=geographic)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="none", zorder=2)
    ax.coastlines(resolution="110m", color="0.3", linewidth=0.6, zorder=3)
    ax.set_xticks(np.arange(130, 291, 30), crs=geographic)
    ax.set_yticks(np.arange(-20, 21, 10), crs=geographic)
    ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(axis="both", labelsize=FONT_SIZE - 1, labelcolor=text_color)


def plot_field(da, significant, title, colorbar_label, filename, cmap,
               text_color, file_suffix, levels=None, ticks=None):
    """Plot and save a gridded field with significance hatching."""
    lon_mesh, lat_mesh = np.meshgrid(da.lon.values, da.lat.values)
    if levels is None:
        levels = symmetric_levels(da)
    projection = ccrs.PlateCarree(central_longitude=210)
    geographic = ccrs.PlateCarree()
    fig = plt.figure(figsize=FIGSIZE)
    ax = plt.axes(projection=projection)
    ax.set_rasterization_zorder(0)

    filled = ax.contourf(
        lon_mesh, lat_mesh, da.values, levels=levels, cmap=cmap, extend="both",
        transform=geographic, zorder=-2,
    )
    sig_values = np.where(np.isfinite(da.values), significant.values.astype(float), np.nan)
    ax.contourf(
        lon_mesh, lat_mesh, sig_values, levels=[0.5, 1.5], colors="none",
        hatches=[".."], transform=geographic, zorder=-1,
    )

    setup_map_axes(ax, text_color)
    colorbar = fig.colorbar(
        filled, ax=ax, orientation="horizontal", pad=0.12, fraction=0.06, aspect=40,
        ticks=ticks,
    )
    colorbar.set_label(colorbar_label, fontsize=FONT_SIZE + 1)
    colorbar.ax.tick_params(labelsize=FONT_SIZE - 1, labelcolor=text_color)
    ax.set_title(title, fontsize=18, pad=15)
    output = OUTPUT_DIR / f"{Path(filename).stem}{file_suffix}{Path(filename).suffix}"
    fig.savefig(output, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def main():
    """Generate the EN4 SST trend figure."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    text_color = "none" if str(letter_color).lower() == "transparent" else letter_color
    file_suffix = "_no_letters" if str(letter_color).lower() in {"white", "none", "transparent"} else ""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": FONT_SIZE,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "text.color": text_color,
        "axes.labelcolor": text_color,
        "axes.titlecolor": text_color,
        "hatch.color": "black",
        "hatch.linewidth": 0.5,
    })

    fields = calculate_fields()
    plot_field(
        fields["sst_trend"],
        fields["sst_trend_significant"],
        "EN4 Sea Surface Temperature Trend (1980–2025)",
        "SST trend (°C per decade)",
        "SST_Trend_1980_2025.svg",
        TREND_CMAP,
        text_color,
        file_suffix,
        levels=TREND_LEVELS,
        ticks=TREND_TICKS,
    )

if __name__ == "__main__":
    main()