"""Additional hold-out period (October-December 2025).

The model, graph and preprocessing statistics are frozen; only the data are
new. The data are built read-only from the acquisition data tree with exactly
the same rules as ``build_share_bundle.py``, the script that produced the
dataset bundle. Stations are not reselected: the same 1,672 bundle stations,
in the same order, remain the graph nodes.

All output is written to ``artifacts/holdout/``; the frozen bundle and the
acquisition data are never written to.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import project_root
from .data import Bundle, bundle_root
from .era5 import COUNTRY_DIRS, ERA5_VARS, _interp_month
from .preprocess import (
    PreprocessParams,
    Prepared,
    apply_params,
    build_raw_matrix,
    temporal_features,
)
from .split import Split

PARAMS_PATH = ("artifacts", "scalers", "params.npz")


# --------------------------------------------------------------------------
# configuration and locations
# --------------------------------------------------------------------------

def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    h = cfg.get("holdout")
    if not h:
        raise KeyError("The `holdout` section is missing from the configuration")
    return h


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else project_root() / path


def holdout_dir(cfg: dict[str, Any]) -> Path:
    return _resolve(settings(cfg)["dir"])


def acquisition_dir(cfg: dict[str, Any]) -> Path:
    path = _resolve(settings(cfg)["acquisition_data_dir"])
    if not path.exists():
        raise FileNotFoundError(f"Acquisition data tree not found: {path}")
    return path


def holdout_index(cfg: dict[str, Any]) -> pd.DatetimeIndex:
    h = settings(cfg)
    return pd.date_range(h["start"], h["end"], freq="h", tz="UTC")


def frozen_stations(cfg: dict[str, Any]) -> pd.DataFrame:
    """The 1,672 frozen bundle stations, sorted by location_id like the graph nodes."""
    st = pd.read_csv(bundle_root(cfg) / cfg["dataset"]["stations_file"])
    return st.sort_values("location_id").reset_index(drop=True)


# --------------------------------------------------------------------------
# PM2.5: build_share_bundle.py rules
# --------------------------------------------------------------------------

def build_pm25(
    cfg: dict[str, Any], t0: pd.Timestamp, t1: pd.Timestamp
) -> pd.DataFrame:
    """Hourly PM2.5 per station over [t0, t1], built exactly like the bundle.

    The steps mirror ``build_share_bundle.py`` line by line: PM2.5 sensors of
    the selected stations, non-empty values, one reading per sensor-hour
    (``keep="last"``), mean across sensors per station-hour, rounded to 3 decimals.
    """
    root = acquisition_dir(cfg)
    stations = frozen_stations(cfg)
    frames = []
    for label, country in COUNTRY_DIRS.items():
        keep_locs = set(
            stations.loc[stations["country"] == label, "location_id"].astype("int64")
        )
        sensors = pd.read_csv(root / country / "audit" / "sensors.csv")
        pm = sensors.loc[(sensors["parameter"] == "pm25")
                         & (sensors["location_id"].isin(keep_locs)),
                         ["sensor_id", "location_id"]].dropna()
        pm["sensor_id"] = pm["sensor_id"].astype("int64")
        pm["location_id"] = pm["location_id"].astype("int64")
        sensor_to_loc = pm.set_index("sensor_id")["location_id"]

        df = pd.read_parquet(root / country / "audit" / "openaq_hourly_index.parquet",
                             columns=["sensor_id", "timestamp_utc", "value"])
        df = df.loc[df["sensor_id"].isin(sensor_to_loc.index)
                    & df["value"].notna()
                    & df["timestamp_utc"].between(t0, t1)]
        df = df.drop_duplicates(["sensor_id", "timestamp_utc"], keep="last")
        df["location_id"] = df["sensor_id"].map(sensor_to_loc)
        hourly = (df.groupby(["location_id", "timestamp_utc"], as_index=False)["value"]
                  .mean())
        hourly.insert(0, "country", label)
        hourly["value"] = hourly["value"].round(3)
        frames.append(hourly)
    out = pd.concat(frames, ignore_index=True)
    return out[["country", "location_id", "timestamp_utc", "value"]]


# --------------------------------------------------------------------------
# ERA5: same interpolation code as era5.py
# --------------------------------------------------------------------------

def months_between(index: pd.DatetimeIndex) -> list[str]:
    return sorted({ts.strftime("%Y-%m") for ts in index})


def extract_era5(cfg: dict[str, Any], months: list[str]) -> pd.DataFrame:
    """Per-station ERA5 from the monthly acquisition files (read only)."""
    root = acquisition_dir(cfg)
    stations = frozen_stations(cfg)
    frames = []
    for label, country in COUNTRY_DIRS.items():
        sub = stations[stations["country"] == label]
        lat = sub["latitude"].to_numpy(dtype=np.float64)
        lon = sub["longitude"].to_numpy(dtype=np.float64)
        ids = sub["location_id"].to_numpy()
        for month in months:
            path = root / country / "raw" / "era5" / f"{month}.zip"
            if not path.exists():
                raise FileNotFoundError(f"ERA5 {label} {month} not found: {path}")
            frames.append(_interp_month(path, lat, lon, ids))
            print(f"  ERA5 {label:<12} {month}  {len(frames[-1]):>9,} rows")
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------
# preprocessing with frozen parameters
# --------------------------------------------------------------------------

def frozen_params() -> PreprocessParams:
    return PreprocessParams.load(project_root().joinpath(*PARAMS_PATH))


def frozen_high_pm(cfg: dict[str, Any]) -> float:
    """Top-decile threshold recorded in the original evaluation."""
    value = settings(cfg).get("high_pm_threshold")
    if value is None:
        raise KeyError("holdout.high_pm_threshold is not set")
    return float(value)


def prepare(
    cfg: dict[str, Any],
    pm25: pd.DataFrame,
    era5: pd.DataFrame,
    index: pd.DatetimeIndex,
) -> Prepared:
    """Assemble hold-out tensors with the frozen train medians and z-scores."""
    params = frozen_params()
    stations = frozen_stations(cfg)
    bundle = Bundle(stations=stations, pm25=pm25, era5=era5, root=holdout_dir(cfg))

    ids = bundle.station_ids
    countries = stations.set_index("location_id").loc[ids, "country"].tolist()
    if ids != list(params.station_ids):
        raise ValueError("Hold-out station order differs from the frozen parameters")
    if countries != list(params.countries):
        raise ValueError("Hold-out station countries differ from the frozen parameters")

    raw, feature_order = build_raw_matrix(bundle, index)
    if feature_order != list(params.feature_order):
        raise ValueError("Hold-out feature order differs from the frozen parameters")

    values, mask = apply_params(raw, params)
    pm25_raw = raw[:, :, feature_order.index("pm25")]
    return Prepared(
        values=values,
        mask=mask,
        temporal=temporal_features(index),
        target=pm25_raw.copy(),
        target_mask=~np.isnan(pm25_raw),
        params=params,
        fixed_high_pm=frozen_high_pm(cfg),
    )


def save(cfg: dict[str, Any], prepared: Prepared, index: pd.DatetimeIndex) -> Path:
    out = holdout_dir(cfg) / "preprocessed"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "values.npy", prepared.values)
    np.save(out / "mask.npy", prepared.mask)
    np.save(out / "temporal.npy", prepared.temporal)
    np.save(out / "target.npy", prepared.target)
    np.save(out / "target_mask.npy", prepared.target_mask)
    meta = {
        "start": str(index[0]),
        "end": str(index[-1]),
        "n_hours": len(index),
        "n_stations": int(prepared.values.shape[1]),
        "fixed_high_pm": prepared.fixed_high_pm,
        "params": "artifacts/scalers/params.npz (frozen, from the train partition)",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load(cfg: dict[str, Any]) -> tuple[Prepared, Split]:
    """Load hold-out tensors and a Split whose holdout partition spans the whole axis."""
    out = holdout_dir(cfg) / "preprocessed"
    if not (out / "meta.json").exists():
        raise FileNotFoundError(
            f"No hold-out data in {out}. Run `stgt holdout-build` first."
        )
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    prepared = Prepared(
        values=np.load(out / "values.npy"),
        mask=np.load(out / "mask.npy"),
        temporal=np.load(out / "temporal.npy"),
        target=np.load(out / "target.npy"),
        target_mask=np.load(out / "target_mask.npy"),
        params=frozen_params(),
        fixed_high_pm=float(meta["fixed_high_pm"]),
    )
    index = pd.date_range(meta["start"], meta["end"], freq="h")
    return prepared, holdout_split(index)


def holdout_split(index: pd.DatetimeIndex) -> Split:
    n = len(index)
    empty = (0, 0)
    return Split(train=empty, val=empty, test=empty, index=index, holdout=(0, n))


# --------------------------------------------------------------------------
# validation gates, checked before the hold-out evaluation
# --------------------------------------------------------------------------

def check_pm25_matches_bundle(cfg: dict[str, Any], t0: str, t1: str) -> dict[str, Any]:
    """Gate 1: rebuilt PM2.5 is identical to the original bundle."""
    t0, t1 = pd.Timestamp(t0, tz="UTC"), pd.Timestamp(t1, tz="UTC")
    rebuilt = build_pm25(cfg, t0, t1)
    old = pd.read_parquet(bundle_root(cfg) / cfg["dataset"]["pm25_file"])
    old["timestamp_utc"] = pd.to_datetime(old["timestamp_utc"], utc=True)
    old = old.loc[old["timestamp_utc"].between(t0, t1)]

    key = ["location_id", "timestamp_utc"]
    a = rebuilt.sort_values(key).reset_index(drop=True)
    b = old.sort_values(key).reset_index(drop=True)
    same_keys = len(a) == len(b) and a[key].equals(b[key])
    max_diff = float(np.abs(a["value"].to_numpy() - b["value"].to_numpy()).max()) \
        if same_keys else float("nan")
    return {"rows_rebuilt": len(a), "rows_bundle": len(b),
            "same_keys": bool(same_keys), "max_abs_diff": max_diff,
            "passed": bool(same_keys and max_diff == 0.0)}


def check_era5_matches_existing(cfg: dict[str, Any], month: str) -> dict[str, Any]:
    """Gate 2: one re-extracted ERA5 month is identical to the existing table."""
    new = extract_era5(cfg, [month])
    path = _resolve(cfg["dataset"]["era5_station_file"])
    old = pd.read_parquet(path)
    old["timestamp_utc"] = pd.to_datetime(old["timestamp_utc"], utc=True)
    lo = pd.Timestamp(f"{month}-01", tz="UTC")
    hi = lo + pd.offsets.MonthBegin(1)
    old = old.loc[(old["timestamp_utc"] >= lo) & (old["timestamp_utc"] < hi)]

    key = ["location_id", "timestamp_utc"]
    a = new.sort_values(key).reset_index(drop=True)
    b = old.sort_values(key).reset_index(drop=True)
    same_keys = len(a) == len(b) and a[key].equals(b[key])
    diffs = {v: float(np.nanmax(np.abs(a[v].to_numpy() - b[v].to_numpy())))
             for v in ERA5_VARS} if same_keys else {}
    return {"rows_new": len(a), "rows_existing": len(b), "same_keys": bool(same_keys),
            "max_abs_diff": diffs,
            "passed": bool(same_keys and all(d == 0.0 for d in diffs.values()))}
