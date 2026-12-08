"""Tests for the additional hold-out period."""

import numpy as np
import pandas as pd
import pytest

from stgt import holdout as ho
from stgt.evaluate import breakdown, high_pm_threshold
from stgt.preprocess import PreprocessParams, Prepared, subset_starts, temporal_features
from stgt.split import Split, chronological_split

CFG_WINDOW = {"window": {"input_hours": 24, "horizons": [1, 3, 6, 12, 24]}}


# --------------------------------------------------------------------------
# hold-out split
# --------------------------------------------------------------------------

def test_holdout_partition_spans_whole_axis():
    index = pd.date_range("2025-10-01", "2025-12-31 23:00", freq="h", tz="UTC")
    split = ho.holdout_split(index)
    assert split.bounds("holdout") == (0, 2208)
    starts = subset_starts(split, "holdout", CFG_WINDOW)
    # the input window and the farthest target lie entirely inside the period
    assert len(starts) == 2208 - 24 - 24 + 1 == 2161
    assert starts[0] == 23 and starts[-1] + 24 == 2207


def test_regular_split_has_no_holdout():
    index = pd.date_range("2024-10-01", periods=100, freq="h", tz="UTC")
    split = chronological_split(index, (0.7, 0.15, 0.15))
    with pytest.raises(ValueError, match="holdout"):
        split.bounds("holdout")


# --------------------------------------------------------------------------
# frozen high-PM2.5 threshold
# --------------------------------------------------------------------------

def _prepared(fixed):
    t, n = 30, 2
    params = PreprocessParams(
        feature_order=["pm25"], station_ids=[1, 2], countries=["Japan", "Thailand"],
        station_median=np.zeros((n, 1), np.float32),
        country_median={"Japan": np.zeros(1, np.float32), "Thailand": np.zeros(1, np.float32)},
        mean=np.zeros(1, np.float32), std=np.ones(1, np.float32),
    )
    target = np.full((t, n), 5.0, np.float32)
    index = pd.date_range("2025-10-01", periods=t, freq="h", tz="UTC")
    return Prepared(
        values=np.zeros((t, n, 1), np.float32), mask=np.ones((t, n, 1), np.uint8),
        temporal=temporal_features(index), target=target,
        target_mask=np.ones((t, n), bool), params=params, fixed_high_pm=fixed,
    ), index


def test_frozen_threshold_used_without_train_partition():
    prepared, index = _prepared(27.0)
    split = ho.holdout_split(index)      # empty train partition
    assert high_pm_threshold(prepared, split) == 27.0


def test_frozen_threshold_defines_high_pm_targets():
    y = np.array([[[10.0], [30.0]]])     # (S=1, N=2, H=1)
    out = breakdown(y, y + 1.0, np.ones_like(y, bool), ["Japan", "Thailand"], 27.0)
    assert out["high_pm"]["n_targets"] == 1
    assert out["high_pm"]["threshold_ug_m3"] == 27.0


# --------------------------------------------------------------------------
# PM2.5: build_share_bundle.py rules
# --------------------------------------------------------------------------

def _acquisition_tree(tmp_path):
    """Fake acquisition data tree: one station with two sensors in Thailand."""
    acq = tmp_path / "acq"
    ts = pd.Timestamp("2025-10-01 00:00", tz="UTC")
    rows = {
        "japan": [(11, ts, 4.0), (11, ts, 6.0),           # duplicate: keep the last one
                  (11, ts + pd.Timedelta(hours=1), None)],  # empty value dropped
        "south_korea": [(21, ts, 8.0), (99, ts, 500.0)],    # sensor 99 is not a selected station
        "thailand": [(31, ts, 10.0), (32, ts, 11.0005)],    # two sensors, one station
    }
    sensors = {
        "japan": [(11, 1, "pm25")],
        "south_korea": [(21, 2, "pm25"), (99, 9, "pm25")],
        "thailand": [(31, 3, "pm25"), (32, 3, "pm25"), (33, 3, "pm10")],
    }
    for country in rows:
        audit = acq / country / "audit"
        audit.mkdir(parents=True)
        pd.DataFrame(sensors[country], columns=["sensor_id", "location_id", "parameter"]) \
            .to_csv(audit / "sensors.csv", index=False)
        pd.DataFrame(rows[country], columns=["sensor_id", "timestamp_utc", "value"]) \
            .to_parquet(audit / "openaq_hourly_index.parquet", index=False)

    bundle = tmp_path / "bundle"
    bundle.mkdir()
    pd.DataFrame({"country": ["Japan", "South Korea", "Thailand"],
                  "location_id": [1, 2, 3], "latitude": [35.0, 37.0, 13.0],
                  "longitude": [139.0, 127.0, 100.0]}).to_csv(bundle / "stations.csv", index=False)
    return {
        "dataset": {"bundle_dir": str(bundle), "stations_file": "stations.csv"},
        "holdout": {"acquisition_data_dir": str(acq), "dir": str(tmp_path / "out")},
    }, ts


def test_pm25_follows_bundle_rules(tmp_path):
    cfg, ts = _acquisition_tree(tmp_path)
    out = ho.build_pm25(cfg, ts, ts + pd.Timedelta(hours=5))
    got = out.set_index("location_id")["value"].to_dict()
    assert got[1] == 6.0                     # last reading of the duplicated sensor-hour
    assert got[2] == 8.0                     # other stations' sensors are excluded
    assert got[3] == pytest.approx(10.5)     # mean of two sensors, rounded to 3 decimals
    assert 9 not in got
    assert len(out) == 3                     # hours with empty values do not appear
    assert list(out.columns) == ["country", "location_id", "timestamp_utc", "value"]


def test_pm25_limited_to_period(tmp_path):
    cfg, ts = _acquisition_tree(tmp_path)
    later = ts + pd.Timedelta(hours=1)
    assert ho.build_pm25(cfg, later, later + pd.Timedelta(hours=3)).empty
