"""Bilinear extraction of gridded ERA5 data to station points.

The dataset bundle stores ERA5 as monthly gridded NetCDF files per country at
0.25 degree resolution, while OpenAQ stations are point coordinates. This
module maps grid values to station coordinates by bilinear interpolation, a
weighted combination of the four surrounding grid points.

The bundle is treated as read-only; output is written to ``artifacts/era5/``.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

from .config import project_root
from .data import bundle_root, era5_station_path

# Country folder name in the bundle <-> value of the country column in stations.csv.
COUNTRY_DIRS = {
    "Japan": "japan",
    "South Korea": "south_korea",
    "Thailand": "thailand",
}

# Variables per ERA5 stream. The accum stream holds one-hour accumulated quantities.
INSTANT_VARS = ("t2m", "d2m", "u10", "v10", "sp", "blh")
ACCUM_VARS = ("tp",)
ERA5_VARS = INSTANT_VARS + ACCUM_VARS

# Native ERA5 units, recorded so conversions are never guessed from names.
UNITS = {
    "t2m": "K",
    "d2m": "K",
    "u10": "m s-1",
    "v10": "m s-1",
    "sp": "Pa",
    "tp": "m",
    "blh": "m",
}

_TIME_NAMES = ("valid_time", "time")
_LAT_NAMES = ("latitude", "lat")
_LON_NAMES = ("longitude", "lon")


def _pick(ds, candidates: tuple[str, ...], what: str) -> str:
    """Pick the coordinate name that actually exists in the dataset."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(
        f"{what} coordinate not found. Looked for {candidates}, "
        f"available: {tuple(ds.coords)}."
    )


def _open_stream(source):
    """Open one ERA5 NetCDF file and standardise its coordinate names.

    ``source`` is a file object; reading from memory avoids NetCDF file locks
    on Windows that would break temporary-directory cleanup.
    """
    import xarray as xr

    ds = xr.open_dataset(source, engine="h5netcdf")
    rename = {
        _pick(ds, _TIME_NAMES, "Time"): "time",
        _pick(ds, _LAT_NAMES, "Latitude"): "lat",
        _pick(ds, _LON_NAMES, "Longitude"): "lon",
    }
    ds = ds.rename({k: v for k, v in rename.items() if k != v})

    # Drop leftover size-one dimensions (e.g. number, expver) so every
    # variable has shape (time, lat, lon).
    for dim in [d for d in ds.dims if d not in ("time", "lat", "lon")]:
        if ds.sizes[dim] == 1:
            ds = ds.squeeze(dim, drop=True)

    # Interpolation needs ascending axes; ERA5 stores latitude descending.
    if ds.sizes["lat"] > 1 and ds["lat"].values[0] > ds["lat"].values[-1]:
        ds = ds.isel(lat=slice(None, None, -1))
    return ds


class BilinearWeights:
    """Indices and weights of the four surrounding grid points for each station.

    Weights are computed once per country and reused for every month,
    variable and timestep, because the ERA5 grid is fixed over the study period.
    """

    __slots__ = ("i", "j", "w11", "w21", "w12", "w22", "outside")

    def __init__(self, grid_lat: np.ndarray, grid_lon: np.ndarray,
                 lat: np.ndarray, lon: np.ndarray) -> None:
        n_lat, n_lon = grid_lat.size, grid_lon.size
        if n_lat < 2 or n_lon < 2:
            raise ValueError("The ERA5 grid needs at least two points on each axis.")

        # Stations outside the grid cannot be interpolated; they are marked NaN
        # instead of being silently extrapolated.
        self.outside = (
            (lat < grid_lat[0]) | (lat > grid_lat[-1])
            | (lon < grid_lon[0]) | (lon > grid_lon[-1])
        )

        i = np.clip(np.searchsorted(grid_lat, lat) - 1, 0, n_lat - 2)
        j = np.clip(np.searchsorted(grid_lon, lon) - 1, 0, n_lon - 2)
        # Relative position from the lower-left corner of the cell, i.e.
        # (y - y1)/(y2 - y1) and (x - x1)/(x2 - x1).
        ty = (lat - grid_lat[i]) / (grid_lat[i + 1] - grid_lat[i])
        tx = (lon - grid_lon[j]) / (grid_lon[j + 1] - grid_lon[j])

        self.i, self.j = i, j
        self.w11 = (1.0 - ty) * (1.0 - tx)
        self.w21 = (1.0 - ty) * tx
        self.w12 = ty * (1.0 - tx)
        self.w22 = ty * tx

    def apply(self, grid: np.ndarray) -> np.ndarray:
        """Apply to a (time, lat, lon) array; returns (time, station)."""
        i, j = self.i, self.j
        out = (
            grid[:, i, j] * self.w11
            + grid[:, i, j + 1] * self.w21
            + grid[:, i + 1, j] * self.w12
            + grid[:, i + 1, j + 1] * self.w22
        )
        if self.outside.any():
            out[:, self.outside] = np.nan
        return out


def _month_zips(grid_dir: Path, country_dir: str) -> list[Path]:
    path = grid_dir / country_dir
    if not path.exists():
        raise FileNotFoundError(f"ERA5 grid directory not found: {path}")
    return sorted(path.glob("*.zip"))


def _interp_month(
    zip_path: Path, lat: np.ndarray, lon: np.ndarray, location_id: np.ndarray
) -> pd.DataFrame:
    """Bilinearly interpolate one month of ERA5 to all stations of one country."""
    columns: dict[str, np.ndarray] = {}
    times: np.ndarray | None = None

    with zipfile.ZipFile(zip_path) as zf:
        members = [n for n in zf.namelist() if n.endswith(".nc")]
        if not members:
            raise ValueError(f"No .nc file inside {zip_path}")

        for member in members:
            ds = _open_stream(io.BytesIO(zf.read(member)))
            try:
                wanted = [v for v in ERA5_VARS if v in ds.data_vars]
                if not wanted:
                    continue

                stream_times = ds["time"].values
                if times is None:
                    times = stream_times
                elif not np.array_equal(times, stream_times):
                    raise ValueError(
                        f"The two ERA5 streams have different time axes in {zip_path.name}."
                    )

                weights = BilinearWeights(
                    ds["lat"].values.astype(np.float64),
                    ds["lon"].values.astype(np.float64),
                    lat,
                    lon,
                )
                for var in wanted:
                    grid = ds[var].transpose("time", "lat", "lon").values
                    columns[var] = weights.apply(grid.astype(np.float64))
            finally:
                ds.close()

    if times is None or not columns:
        raise ValueError(f"No recognised ERA5 variable in {zip_path}")

    n_time, n_station = len(times), len(location_id)
    frame = pd.DataFrame(
        {
            "location_id": np.tile(location_id, n_time),
            "timestamp_utc": np.repeat(times, n_station),
            **{var: values.reshape(-1).astype(np.float32) for var, values in columns.items()},
        }
    )
    frame["timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    cols = ["location_id", "timestamp_utc", *[v for v in ERA5_VARS if v in columns]]
    return frame.loc[:, cols]


def iter_country_months(
    cfg: dict[str, Any], stations: pd.DataFrame
) -> Iterator[tuple[str, Path, pd.DataFrame]]:
    """Yield one table per country per month, one at a time to save memory."""
    grid_dir = bundle_root(cfg) / cfg["dataset"]["era5_grid_dir"]

    for country, country_dir in COUNTRY_DIRS.items():
        subset = stations[stations["country"] == country]
        if subset.empty:
            continue
        lat = subset["latitude"].to_numpy(dtype=np.float64)
        lon = subset["longitude"].to_numpy(dtype=np.float64)
        location_id = subset["location_id"].to_numpy()

        for zip_path in _month_zips(grid_dir, country_dir):
            yield country, zip_path, _interp_month(zip_path, lat, lon, location_id)


def extract(cfg: dict[str, Any], stations: pd.DataFrame, overwrite: bool = False) -> Path:
    """Write ``era5_station_hourly.parquet`` from the monthly grids in the bundle.

    Output is written incrementally per country per month, so the full table
    (about 14.6 million rows) is never held in memory at once.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_path = era5_station_path(cfg)
    if out_path.exists() and not overwrite:
        raise FileExistsError(
            f"{out_path} already exists. Re-run with --overwrite to replace it."
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = out_path.with_suffix(".parquet.partial")
    writer: pq.ParquetWriter | None = None
    n_rows = 0
    nan_counts: dict[str, int] = {v: 0 for v in ERA5_VARS}

    try:
        for country, zip_path, frame in iter_country_months(cfg, stations):
            for var in ERA5_VARS:
                if var in frame:
                    nan_counts[var] += int(frame[var].isna().sum())
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema, compression="zstd")
            writer.write_table(table)
            n_rows += len(frame)
            print(f"  {country:<12} {zip_path.stem}  {len(frame):>9,} rows")
    finally:
        if writer is not None:
            writer.close()

    tmp_path.replace(out_path)

    total_nan = sum(nan_counts.values())
    if total_nan:
        rincian = ", ".join(f"{k}={v:,}" for k, v in nan_counts.items() if v)
        print(
            f"\nWarning: {total_nan:,} NaN values after interpolation ({rincian}).\n"
            "NaN appears when a station lies outside the ERA5 grid."
        )
    print(f"\n{n_rows:,} rows written to {out_path.relative_to(project_root())}")
    return out_path
