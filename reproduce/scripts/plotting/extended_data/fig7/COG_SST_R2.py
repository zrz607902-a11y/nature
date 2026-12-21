"""Compare annual tuna CPUE centers with EN4 SST and D20."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------- configuration -----------------------
START, END = 1980, 2025
LAT_RANGE = (-20, 20)
LON_RANGE = (210, 290)
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "extended_data" / "fig7"
FIGURE_DIR = PROJECT_ROOT / "figures" / "extended_data" / "fig7"
TUNA = RAW_DATA_DIR / "biology" / "PublicPSTunaSetType.csv"
TEMP_TEMPLATE = str(RAW_DATA_DIR / "EN4" / "depth_std" / "quadratic_yearly" / "quadratic_{year}.nc")
D20_TEMPLATE = TEMP_TEMPLATE
CACHE_PATH = PROCESSED_DIR / "COG_SST_D20_Annual_TS_1980_2025_lat-20_20_lon210_290.nc"
OUT = FIGURE_DIR
SPECIES = {"BET": "Bigeye (BET)", "SKJ": "Skipjack (SKJ)", "YFT": "Yellowfin (YFT)"}
TEMP_VAR = "temperature"
TEMP_UNITS_IF_MISSING = "K"    # source workflow treats temperature as Kelvin
MAX_SURFACE_DEPTH_M = 10.0    # reject a deeper first level
MIN_MONTHS = 12               # require all 12 months for an annual SST
MIN_AREA_FRACTION = 0.95     # relative to fixed reference ocean support
MIN_PAIRED_YEARS = 10
letter_color = "black"
no_letters = str(letter_color).lower() in {"white", "none", "transparent"}
file_suffix = "_no_letters" if no_letters else ""
# COG intentionally retains the original latitude-only spatial filter.
# The original code has no longitude filter for fisheries data.
# -------------------------------------------------------------


def compute_cog():
    """Calculate annual CPUE-weighted longitude centers for each species."""
    d = pd.read_csv(TUNA)
    d = d[d.LatC1.between(-20, 20) & d.Year.between(START, END)].copy()
    if d.empty:
        raise ValueError("No fisheries records in the requested years/latitude band")
    d["Date"] = pd.to_datetime(d[["Year", "Month"]].assign(DAY=1))
    d["Lon"] = np.round(np.mod(d.LonC1, 360.0)).astype(int) % 360
    out = {}
    for sp in SPECIES:
        a = d.groupby(["Date", "Lon"])[[sp, "NumSets"]].sum().reset_index()
        a = a[a.NumSets > 0]
        if a.empty:
            raise ValueError(f"No positive-effort records for {sp}")
        a["CPUE"] = a[sp] / a.NumSets
        m = a.pivot(index="Date", columns="Lon", values="CPUE")
        dates = pd.date_range(m.index.min(), m.index.max(), freq="MS")
        lons = np.arange(a.Lon.min(), a.Lon.max()+1)
        m = m.reindex(index=dates, columns=lons).fillna(0)
        sm = pd.DataFrame(gaussian_filter(m.values, (18, 2), mode="reflect"),
                          index=dates, columns=lons)
        lo, hi = sm.min(axis=1), sm.max(axis=1)
        z = sm.subtract(lo, axis=0).divide((hi-lo).replace(0, 1), axis=0)
        monthly = z.mul(z.columns, axis=1).sum(axis=1) / z.sum(axis=1).replace(0, 1)
        out[sp] = monthly.groupby(monthly.index.year).mean()
    return pd.DataFrame(out).rename_axis("year")


def surface_field(ds):
    """Select the shallow EN4 temperature field and normalize its coordinates."""
    da = ds[TEMP_VAR]
    depth = next((n for n in ("depth", "depth_std", "lev") if n in da.dims), None)
    lat = next((n for n in ("lat", "latitude") if n in da.dims), None)
    lon = next((n for n in ("lon", "longitude") if n in da.dims), None)
    time = next((n for n in ("time", "month") if n in da.dims), None)
    if None in (depth, lat, lon, time):
        raise ValueError(f"Cannot identify temperature dimensions: {da.dims}")
    depths = np.asarray(da[depth].values, dtype=float)
    idx = int(np.nanargmin(np.abs(depths)))
    actual_depth = float(depths[idx])
    if abs(actual_depth) > MAX_SURFACE_DEPTH_M:
        raise ValueError(f"Shallowest temperature level is {actual_depth} m, not SST")
    da = da.isel({depth: idx}, drop=True)
    da = da.rename({n: new for n, new in ((lat, "lat"), (lon, "lon"), (time, "time")) if n != new})
    da = da.assign_coords(lon=da.lon % 360).sortby("lon").sortby("lat")
    da = da.sel(lat=slice(*LAT_RANGE), lon=slice(*LON_RANGE))
    if da.sizes["lat"] < 2 or da.sizes["lon"] < 2:
        raise ValueError("SST region is empty or has insufficient grid coordinates")
    if set(da.dims) != {"time", "lat", "lon"}:
        raise ValueError(f"Unexpected extra temperature dimensions: {da.dims}")
    units = str(ds[TEMP_VAR].attrs.get("units", TEMP_UNITS_IF_MISSING)).lower().strip()
    if units in {"k", "kelvin", "degrees_k", "degree_kelvin"}:
        da = da - 273.15
    elif units not in {"c", "degc", "degree_celsius", "degrees_celsius", "celsius", "°c"}:
        raise ValueError(f"Unrecognized temperature units: {units!r}")
    return da.transpose("time", "lat", "lon").load(), actual_depth


def area_weights(da):
    """Spherical cell areas (constant R² omitted), clipped to regional edges."""
    def edges(v, lo, hi):
        v = np.asarray(v, dtype=float)
        e = np.r_[v[0]-(v[1]-v[0])/2, (v[:-1]+v[1:])/2, v[-1]+(v[-1]-v[-2])/2]
        return np.clip(e, lo, hi)
    lat_e = np.deg2rad(edges(da.lat, *LAT_RANGE))
    lon_e = np.deg2rad(edges(da.lon, *LON_RANGE))
    w = np.diff(np.sin(lat_e))[:, None] * np.diff(lon_e)[None, :]
    return xr.DataArray(w, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})


def annual_sst():
    """Calculate annual area-weighted SST from monthly EN4 fields."""
    records = []
    reference = weights = ocean = None
    for year in range(START, END+1):
        path = Path(TEMP_TEMPLATE.format(year=year))
        if not path.is_file():
            print(f"Missing EN4 year: {year}")
            continue
        with xr.open_dataset(path) as ds:
            da, z = surface_field(ds)
        if reference is None:
            reference = da
            weights = area_weights(da)
            ocean = da.notnull().any("time")
        elif not (np.array_equal(da.lat, reference.lat) and np.array_equal(da.lon, reference.lon)):
            raise ValueError(f"EN4 horizontal grid changed in {year}")
        if np.issubdtype(da.time.dtype, np.datetime64):
            if not np.all(da.time.dt.year.values == year):
                raise ValueError(f"Unexpected year coordinates in {path}")
            months = da.time.dt.month.values.astype(int)
            days = da.time.dt.days_in_month.values.astype(float)
        else:
            months = np.asarray(da.time.values, dtype=float)
            if not np.all(np.isfinite(months)) or not np.all(months == np.floor(months)) or not np.all((months >= 1) & (months <= 12)):
                raise ValueError(f"Numeric month coordinates must be 1..12: {path}")
            months = months.astype(int)
            days = np.array([pd.Timestamp(year, int(m), 1).days_in_month for m in months], float)
        if len(np.unique(months)) != len(months):
            raise ValueError(f"Duplicate monthly records in {path}")
        masked_w = weights.where(ocean, 0)
        coverage = masked_w.where(da.notnull(), 0).sum(("lat", "lon")) / masked_w.sum()
        monthly = da.where(ocean).weighted(masked_w).mean(("lat", "lon"))
        valid = np.isfinite(monthly.values) & (coverage.values >= MIN_AREA_FRACTION)
        good_months = int(valid.sum())
        value = float(np.average(monthly.values[valid], weights=days[valid])) if good_months >= MIN_MONTHS else np.nan
        records.append({"year": year, "sst_c": value, "surface_depth_m": z,
                        "valid_months": good_months, "min_area_fraction": float(coverage.min())})
        print(f"{year}: SST={value:.3f} °C; surface={z:g} m; months={good_months}")
    if not records:
        raise ValueError("No EN4 files found")
    frame = pd.DataFrame(records).set_index("year")
    if frame.surface_depth_m.nunique() > 1:
        raise ValueError("Surface depth changed between years; inspect EN4 levels")
    return frame


def annual_d20():
    """Calculate annual area-mean depth of the 20 °C isotherm."""
    records = []
    reference_lat = reference_lon = None
    for year in range(START, END + 1):
        path = Path(D20_TEMPLATE.format(year=year))
        if not path.is_file():
            print(f"Missing EN4 D20 year: {year}")
            continue
        with xr.open_dataset(path) as ds:
            temp_name = next((name for name in ("temperature", "temp") if name in ds.data_vars),
                             next(iter(ds.data_vars)))
            da = ds[temp_name]
            depth = next((name for name in ("depth", "depth_std", "lev") if name in da.dims), None)
            lat = next((name for name in ("lat", "latitude") if name in da.dims), None)
            lon = next((name for name in ("lon", "longitude") if name in da.dims), None)
            time = next((name for name in ("time", "month") if name in da.dims), None)
            if None in (depth, lat, lon, time):
                raise ValueError(f"Cannot identify D20 temperature dimensions: {da.dims}")
            da = da.rename({old: new for old, new in ((depth, "depth"), (lat, "lat"),
                                                        (lon, "lon"), (time, "time")) if old != new})
            da = da.assign_coords(lon=da.lon % 360).sortby("lon").sortby("lat")
            da = da.sel(lat=slice(*LAT_RANGE), lon=slice(*LON_RANGE), depth=slice(0, 500)).load() - 273.15
            if da.sizes.get("time", 0) == 0 or da.sizes.get("depth", 0) < 2:
                print(f"Skipping {year}: insufficient time/depth levels for D20")
                continue
            temp_c = da
            delta = temp_c - 20.0
            delta_next = delta.shift(depth=-1)
            crossing = (delta >= 0) & (delta_next < 0)
            z1 = temp_c.depth.broadcast_like(delta).where(crossing)
            z2 = temp_c.depth.shift(depth=-1).broadcast_like(delta).where(crossing)
            t1, t2 = delta.where(crossing), delta_next.where(crossing)
            d20_month = z1 - t1 * (z2 - z1) / (t2 - t1)
            d20_month = d20_month.max(dim="depth", skipna=True)
            d20_month = d20_month.where(temp_c.max(dim="depth") >= 20.0)
            d20_year = d20_month.mean(dim="time", skipna=True)
            lat_values = np.asarray(d20_year.lat.values, dtype=float)
            lon_values = np.asarray(d20_year.lon.values, dtype=float)
            if reference_lat is None:
                reference_lat, reference_lon = lat_values, lon_values
            elif not (np.array_equal(lat_values, reference_lat) and np.array_equal(lon_values, reference_lon)):
                raise ValueError(f"D20 grid changed in {year}")
            weights = np.cos(np.deg2rad(lat_values))[:, None] * np.ones((1, len(lon_values)))
            values = d20_year.values
            valid = np.isfinite(values)
            area_mean = (float(np.sum(values[valid] * weights[valid]) / np.sum(weights[valid]))
                         if valid.any() else np.nan)
            records.append({"year": year, "d20_m": area_mean,
                            "valid_grid_cells": int(valid.sum()),
                            "valid_area_fraction": float(weights[valid].sum() / weights.sum())})
            print(f"{year}: area-mean D20={area_mean:.2f} m; valid cells={valid.sum():,}")
    if not records:
        raise ValueError("No annual D20 values were computed")
    return pd.DataFrame(records).set_index("year").sort_index()


def load_environment_cache(path):
    """Load annual SST and D20 values when a compatible cache is available."""
    if not path.is_file():
        return None
    try:
        with xr.open_dataset(path) as ds:
            required = {"sst_c", "d20_m"}
            if not required.issubset(ds.data_vars):
                raise ValueError(f"Cache must contain {sorted(required)}")
            if (int(ds.attrs.get("start_year", -1)) != START
                    or int(ds.attrs.get("end_year", -1)) != END
                    or str(ds.attrs.get("lat_range", "")) != str(LAT_RANGE)
                    or str(ds.attrs.get("lon_range", "")) != str(LON_RANGE)):
                raise ValueError("Cache settings do not match the configured years or region")
            frame = ds.load().to_dataframe()
        frame.index.name = "year"
        print(f"Loaded annual SST and D20 cache: {path}")
        return frame.sort_index()
    except Exception as exc:
        raise RuntimeError(
            f"Found an existing cache but could not use it: {path}. "
            "Fix or remove the cache to regenerate summaries from EN4."
        ) from exc


def save_environment_cache(sst, d20, path):
    """Save annual SST and D20 summaries together as a portable NetCDF file."""
    frame = sst.join(d20, how="outer").sort_index()
    ds = frame.to_xarray()
    ds.attrs.update({
        "start_year": START,
        "end_year": END,
        "lat_range": str(LAT_RANGE),
        "lon_range": str(LON_RANGE),
        "description": "Annual regional EN4 SST and area-mean D20 summaries",
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(path, engine="scipy")
    print(f"Saved annual SST and D20 cache: {path}")


def plot_combined_r2(sst_values, sst_labels, d20_values, d20_labels):
    """Plot species-level R² values for SST and D20 correlations."""
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 13, "svg.fonttype": "none",
                         "text.color": letter_color, "axes.labelcolor": letter_color,
                         "axes.titlecolor": letter_color})
    fig, ax = plt.subplots(figsize=(10, 6.5))
    centers = np.arange(3)
    width = .34
    bars_sst = ax.bar(centers - width/2, sst_values, width=width,
                      color="#8f9b72", edgecolor="#555555", linewidth=1.1, label="SST")
    bars_d20 = ax.bar(centers + width/2, d20_values, width=width,
                      color="#4f86a6", edgecolor="#555555", linewidth=1.1, label="D20")
    for species_name, bars, labels in ((list(SPECIES.values()), bars_sst, sst_labels),
                                       (list(SPECIES.values()), bars_d20, d20_labels)):
        for species, bar, value_label in zip(species_name, bars, labels):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.025,
                    f"{value_label}",
                    ha="center", va="bottom", fontsize=12, linespacing=1.05,
                    color=letter_color)
    ax.set_xticks(centers, list(SPECIES.values()))
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, .2))
    ax.set_ylabel("R²")
    ax.set_title("Annual CPUE COG versus SST and D20" +
                 (" (detrended)" if DETREND else ""))
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(direction="out", color="black", labelcolor=letter_color)
    ax.legend(frameon=False, loc="upper left", labelcolor=letter_color)
    fig.text(.5, .025, "* p < 0.05   ** p < 0.01   *** p < 0.001", ha="center", fontsize=10, color=letter_color)
    fig.tight_layout(rect=(0, .06, 1, 1))
    path = OUT / f"COG_SST_D20_R2_combined_bar{file_suffix}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved combined comparison: {path}")
# Choose one series treatment; only one three-bar SVG is saved.
DETREND = False


def main():
    """Read cached EN4 summaries or calculate and cache them when absent."""
    OUT.mkdir(parents=True, exist_ok=True)
    env = load_environment_cache(CACHE_PATH)
    if env is None:
        print("EN4 summary cache not found; calculating annual SST and D20 from raw EN4 files.")
        sst = annual_sst()
        d20 = annual_d20()
        save_environment_cache(sst, d20, CACHE_PATH)
        env = sst.join(d20, how="outer").sort_index()
    sst = env[["sst_c"]]
    d20 = env[["d20_m"]]
    cog = compute_cog()
    joined = cog.join(sst, how="outer").sort_index()
    values, labels = [], []
    for sp in SPECIES:
        pair = joined[["sst_c", sp]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(pair) < MIN_PAIRED_YEARS:
            raise ValueError(f"{sp}: only {len(pair)} paired years")
        years = pair.index.to_numpy(float)
        x, y = pair.sst_c.to_numpy(), pair[sp].to_numpy()
        if DETREND:
            tx, ty = linregress(years, x), linregress(years, y)
            x = x - (tx.intercept + tx.slope*years)
            y = y - (ty.intercept + ty.slope*years)
        if np.std(x) == 0 or np.std(y) == 0:
            raise ValueError(f"{sp}: constant paired series")
        r, p = pearsonr(x, y)
        values.append(r*r)
        stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        labels.append(f"{r*r:.4f}{stars}")
        print(f"{sp}: r={r:+.4f}, R²={r*r:.4f}, p={p:.6g}, n={len(pair)}")
    print(f"SST bounds: latitude={LAT_RANGE}, longitude={LON_RANGE}")

    joined_d20 = cog.join(d20[["d20_m"]], how="inner").replace([np.inf, -np.inf], np.nan).sort_index()
    d20_values, d20_labels = [], []
    for sp in SPECIES:
        pair = joined_d20[["d20_m", sp]].dropna()
        if len(pair) < MIN_PAIRED_YEARS:
            raise ValueError(f"{sp}: only {len(pair)} paired COG-D20 years")
        years = pair.index.to_numpy(float)
        x, y = pair.d20_m.to_numpy(), pair[sp].to_numpy()
        if DETREND:
            tx, ty = linregress(years, x), linregress(years, y)
            x = x - (tx.intercept + tx.slope*years)
            y = y - (ty.intercept + ty.slope*years)
        if np.std(x) == 0 or np.std(y) == 0:
            raise ValueError(f"{sp}: constant paired COG-D20 series")
        r, p = pearsonr(x, y)
        d20_values.append(r*r)
        stars = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""
        d20_labels.append(f"{r*r:.4f}{stars}")
        print(f"{sp} vs area-mean D20: r={r:+.4f}, R²={r*r:.4f}, p={p:.6g}, n={len(pair)}")
    plot_combined_r2(values, labels, d20_values, d20_labels)
    print(f"D20 bounds: latitude={LAT_RANGE}, longitude={LON_RANGE}; area-weighted by cos(latitude)")


if __name__ == "__main__":
    main()