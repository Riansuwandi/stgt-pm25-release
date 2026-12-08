"""Loading of the frozen dataset bundle.

The bundle is treated as read-only input. No step in this package writes back
to the bundle directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .config import project_root


@dataclass
class Bundle:
    """Contents of one selected dataset bundle."""

    stations: pd.DataFrame          # one row per station, including lat/lon
    pm25: pd.DataFrame              # country, location_id, timestamp_utc, value
    era5: pd.DataFrame | None       # location_id, timestamp_utc, <meteorological variables>
    root: Path

    @property
    def station_ids(self) -> list[int]:
        """Graph node order, used consistently across the whole pipeline."""
        return sorted(self.stations["location_id"].tolist())


def bundle_root(cfg: dict[str, Any]) -> Path:
    """Frozen bundle directory. Read only, never written to."""
    root = Path(cfg["dataset"]["bundle_dir"])
    return root if root.is_absolute() else project_root() / root


def era5_station_path(cfg: dict[str, Any]) -> Path:
    """Location of the per-station ERA5 table, relative to the repository root."""
    path = Path(cfg["dataset"]["era5_station_file"])
    return path if path.is_absolute() else project_root() / path


def load_bundle(cfg: dict[str, Any], require_era5: bool = True) -> Bundle:
    """Load stations.csv, pm25_hourly.parquet and the per-station ERA5 table."""
    ds = cfg["dataset"]
    root = bundle_root(cfg)
    if not root.exists():
        raise FileNotFoundError(
            f"Bundle directory not found: {root}\n"
            "Place the dataset bundle (or a symlink to it) at this path; see README."
        )

    stations = pd.read_csv(root / ds["stations_file"])
    pm25 = pd.read_parquet(root / ds["pm25_file"])
    pm25["timestamp_utc"] = pd.to_datetime(pm25["timestamp_utc"], utc=True)

    era5_path = era5_station_path(cfg)
    era5: pd.DataFrame | None = None
    if era5_path.exists():
        era5 = pd.read_parquet(era5_path)
        era5["timestamp_utc"] = pd.to_datetime(era5["timestamp_utc"], utc=True)
    elif require_era5:
        raise FileNotFoundError(
            f"Per-station ERA5 table not found: {era5_path}\n"
            "Run `stgt extract-era5` first; the bundle only holds monthly gridded "
            "NetCDF files, not per-station values."
        )
    return Bundle(stations=stations, pm25=pm25, era5=era5, root=root)


def hourly_index(cfg: dict[str, Any]) -> pd.DatetimeIndex:
    """Complete hourly time axis for the study period (no gaps)."""
    period = cfg["dataset"]["period"]
    return pd.date_range(period["start"], period["end"], freq="h", tz="UTC")


def to_wide(
    frame: pd.DataFrame,
    station_ids: list[int],
    index: pd.DatetimeIndex,
    value_col: str = "value",
) -> pd.DataFrame:
    """Convert a long table into a time x station matrix.

    Hours without observations become NaN instead of being dropped, so the
    data availability pattern is preserved for later steps.
    """
    wide = frame.pivot_table(
        index="timestamp_utc", columns="location_id", values=value_col, aggfunc="mean"
    )
    return wide.reindex(index=index, columns=station_ids)
