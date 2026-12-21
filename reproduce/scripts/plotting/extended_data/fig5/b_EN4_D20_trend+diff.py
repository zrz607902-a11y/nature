"""Map the 1980-2025 trend in EN4 20°C isotherm depth."""

from pathlib import Path
import time
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pymannkendall as mk
import xarray as xr
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter

warnings.filterwarnings("ignore")

plt.rcParams["hatch.color"] = "black"
plt.rcParams["hatch.linewidth"] = 0.5
plt.rcParams["svg.fonttype"] = "path"

LETTER_COLOR = "black"
TEXT_COLOR = "none" if str(LETTER_COLOR).lower() == "transparent" else LETTER_COLOR
FILE_SUFFIX = (
    "_no_letters"
    if str(LETTER_COLOR).lower() in {"white", "none", "transparent"}
    else ""
)
plt.rcParams["text.color"] = TEXT_COLOR
plt.rcParams["axes.labelcolor"] = TEXT_COLOR
plt.rcParams["axes.titlecolor"] = TEXT_COLOR

PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "EN4" / "depth_std" / "quadratic_yearly"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig5"
FIGURE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig5"
CACHE_FILE = PROCESSED_DIR / "EN4_D20_Trend_130_290_cache.nc"

LAT_RANGE = (-20, 20)
LON_RANGE = (130, 290)
YEARS = np.arange(1980, 2026)
MIN_VALID_YEARS = 10

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


def adjust_coords(dataset):
    """Normalize longitude and latitude coordinate names and order."""
    adjusted = dataset.copy()
    lon_name = "lon" if "lon" in adjusted.coords else "longitude"
    lat_name = "lat" if "lat" in adjusted.coords else "latitude"
    adjusted[lon_name] = adjusted[lon_name] % 360
    return adjusted.sortby(lon_name).sortby(lat_name)


def calc_d20(temperature, depth_name):
    """Interpolate the deepest downward crossing of 20°C."""
    offset = temperature - 20.0
    next_offset = offset.shift(**{depth_name: -1})
    crossings = (offset >= 0) & (next_offset < 0)

    z1 = temperature[depth_name].broadcast_like(offset).where(crossings)
    z2 = (
        temperature[depth_name]
        .shift(**{depth_name: -1})
        .broadcast_like(offset)
        .where(crossings)
    )
    t1 = offset.where(crossings)
    t2 = next_offset.where(crossings)

    d20 = z1 - t1 * (z2 - z1) / (t2 - t1)
    d20 = d20.max(dim=depth_name, skipna=True)
    return d20.where(temperature.max(dim=depth_name) >= 20.0)


def get_mk_wrapper(year_values):
    """Return a grid-cell function yielding trend per decade and MK significance."""
    def calculate_cell(values):
        valid = np.isfinite(values)
        if valid.sum() < MIN_VALID_YEARS:
            return np.nan, np.nan

        try:
            result = mk.original_test(values[valid])
            slope = np.polyfit(year_values[valid], values[valid], 1)[0] * 10
            return slope, float(result.p < 0.05)
        except Exception:
            return np.nan, np.nan

    return calculate_cell


def calculate_trend():
    """Extract annual D20 fields and calculate their trend and significance."""
    yearly_fields = []
    for year in YEARS:
        source_file = RAW_DATA_DIR / f"quadratic_{year}.nc"
        if not source_file.is_file():
            print(f"Missing EN4 input, skipping: {source_file}")
            continue

        for attempt in range(5):
            dataset = None
            try:
                with xr.open_dataset(source_file) as raw:
                    dataset = adjust_coords(raw)
                    temp_name = next(
                        (name for name in ("temperature", "temp") if name in dataset.data_vars),
                        next(iter(dataset.data_vars)),
                    )
                    depth_name = next(
                        (name for name in ("depth", "depth_std", "lev") if name in dataset.dims),
                        None,
                    )
                    if depth_name is None:
                        raise ValueError(f"No depth dimension found in {source_file}")

                    lat_name = "lat" if "lat" in dataset.dims else "latitude"
                    lon_name = "lon" if "lon" in dataset.dims else "longitude"
                    temperature = dataset[temp_name].sel(
                        **{
                            lat_name: slice(*LAT_RANGE),
                            lon_name: slice(*LON_RANGE),
                            depth_name: slice(0, 500),
                        }
                    ).load() - 273.15

                    monthly_d20 = calc_d20(temperature, depth_name)
                    if "time" in monthly_d20.dims:
                        annual_d20 = monthly_d20.mean(dim="time", skipna=True)
                    else:
                        annual_d20 = monthly_d20
                    yearly_fields.append(annual_d20.assign_coords(year=year).load())
                break
            except Exception as exc:
                print(f"Read attempt {attempt + 1}/5 failed for {year}: {exc}")
                if attempt < 4:
                    time.sleep(5)

    if not yearly_fields:
        raise RuntimeError(f"No EN4 annual files were available in {RAW_DATA_DIR}")

    d20_by_year = xr.concat(yearly_fields, dim="year").sortby("year")
    year_values = np.asarray(d20_by_year["year"].values, dtype=float)
    calculate_cell = get_mk_wrapper(year_values)
    cell_stats = np.apply_along_axis(calculate_cell, axis=0, arr=d20_by_year.values)

    trend = xr.DataArray(
        cell_stats[..., 0],
        coords={"lat": d20_by_year.lat, "lon": d20_by_year.lon},
        dims=("lat", "lon"),
        name="d20_trend",
        attrs={"units": "m decade-1", "long_name": "20°C isotherm depth trend"},
    )
    significant = xr.DataArray(
        cell_stats[..., 1],
        coords={"lat": d20_by_year.lat, "lon": d20_by_year.lon},
        dims=("lat", "lon"),
        name="d20_sig",
        attrs={"long_name": "Mann-Kendall significance at p < 0.05"},
    )
    return xr.Dataset({"d20_trend": trend, "d20_sig": significant})


if CACHE_FILE.is_file():
    print(f"Loading D20 trend cache: {CACHE_FILE}")
    with xr.open_dataset(CACHE_FILE) as cache:
        missing = {"d20_trend", "d20_sig"} - set(cache.data_vars)
        if missing:
            raise ValueError(f"Trend cache is missing variables: {sorted(missing)}")
        trend = cache["d20_trend"].load()
        significance = cache["d20_sig"].load()
else:
    print("Calculating EN4 D20 trend...")
    trend_dataset = calculate_trend()
    trend = trend_dataset["d20_trend"]
    significance = trend_dataset["d20_sig"]
    trend_dataset.to_netcdf(CACHE_FILE)
    print(f"Saved D20 trend cache: {CACHE_FILE}")

lon_mesh, lat_mesh = np.meshgrid(trend.lon.values, trend.lat.values)
fig = plt.figure(figsize=(12, 6))
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=210))
ax.set_rasterization_zorder(0)

levels = np.linspace(-10, 10, 11)
filled = ax.contourf(
    lon_mesh,
    lat_mesh,
    trend.values,
    cmap="PRGn",
    levels=levels,
    extend="both",
    transform=ccrs.PlateCarree(),
    zorder=-2,
)
significance_mask = np.where(
    np.isnan(trend.values), np.nan, (significance.values == 1).astype(float)
)
ax.contourf(
    lon_mesh,
    lat_mesh,
    significance_mask,
    levels=[0.5, 1.5],
    colors="none",
    hatches=[".."],
    transform=ccrs.PlateCarree(),
    zorder=-1,
)

ax.set_extent([LON_RANGE[0], LON_RANGE[1], LAT_RANGE[0], LAT_RANGE[1]], crs=ccrs.PlateCarree())
ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="none", zorder=2)
ax.set_xticks(np.arange(LON_RANGE[0], LON_RANGE[1] + 1, 30), crs=ccrs.PlateCarree())
ax.set_yticks(np.arange(LAT_RANGE[0], LAT_RANGE[1] + 1, 10), crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(LongitudeFormatter(zero_direction_label=True))
ax.yaxis.set_major_formatter(LatitudeFormatter())
ax.tick_params(axis="both", labelsize=14, labelcolor=TEXT_COLOR)

colorbar = fig.colorbar(
    filled,
    ax=ax,
    orientation="horizontal",
    pad=0.12,
    fraction=0.06,
    aspect=40,
)
colorbar.set_label("Trend (m decade$^{-1}$)", fontsize=15, color=TEXT_COLOR)
colorbar.ax.tick_params(labelsize=13, labelcolor=TEXT_COLOR)
ax.set_title("20°C Isotherm Depth Trend", fontsize=18, pad=15)

figure_file = FIGURE_DIR / f"b_EN4_D20_Trend_1980_2025_Stippled{FILE_SUFFIX}.svg"
fig.savefig(figure_file, format="svg", dpi=600, bbox_inches="tight")
plt.close(fig)
print(f"Saved D20 trend map: {figure_file}")