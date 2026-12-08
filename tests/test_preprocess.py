"""Tests for preprocessing.

The focus is on rules that must never be broken: parameters come from the
train partition only, the mask is built before imputation, and targets are
never imputed.
"""

import numpy as np
import pandas as pd
import pytest

from stgt.preprocess import (
    Prepared,
    PreprocessParams,
    apply_params,
    assemble_inputs,
    assemble_targets,
    cyclic_encode,
    fit_params,
    missingness_mask,
    temporal_features,
    wind_speed,
)
from stgt.split import chronological_split

FEATURES = ["pm25", "t2m", "wind_speed"]
INDEX = pd.date_range("2024-10-01", periods=400, freq="h", tz="UTC")


def _split():
    return chronological_split(INDEX, (0.70, 0.15, 0.15))


def _raw(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(10.0, 3.0, size=(len(INDEX), 4, len(FEATURES))).astype(np.float32)


# --------------------------------------------------------------------------
# mask and imputation
# --------------------------------------------------------------------------

def test_mask_marks_missing_values_before_imputation():
    raw = _raw()
    raw[5, 2, 0] = np.nan
    mask = missingness_mask(raw)
    assert mask[5, 2, 0] == 0
    assert mask.sum() == raw.size - 1


def test_imputation_uses_the_station_median():
    raw = _raw()
    raw[3, 1, 0] = np.nan
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, mask = apply_params(raw, params)

    # The filled value must equal station 1's median for feature 0, in the
    # normalised space.
    expected = (params.station_median[1, 0] - params.mean[0]) / params.std[0]
    assert values[3, 1, 0] == pytest.approx(expected, rel=1e-5)
    assert mask[3, 1, 0] == 0


def test_country_median_used_for_empty_station():
    """A station without valid train observations falls back to its country median."""
    raw = _raw()
    split = _split()
    lo, hi = split.bounds("train")
    raw[lo:hi, 2, 0] = np.nan          # station 2 has no pm25 in train

    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    assert np.isnan(params.station_median[2, 0])

    values, _ = apply_params(raw, params)
    assert np.isfinite(values[lo:hi, 2, 0]).all()
    expected = (params.country_median["JP"][0] - params.mean[0]) / params.std[0]
    assert values[lo, 2, 0] == pytest.approx(expected, rel=1e-5)


def test_no_nan_left_after_imputation():
    raw = _raw()
    rng = np.random.default_rng(1)
    holes = rng.random(raw.shape) < 0.2
    raw[holes] = np.nan
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, mask = apply_params(raw, params)
    assert np.isfinite(values).all()
    assert mask.sum() == (~holes).sum()


# --------------------------------------------------------------------------
# normalisation from train only
# --------------------------------------------------------------------------

def test_statistics_from_train_partition_only():
    """Changing val/test must not shift the normalisation parameters."""
    raw = _raw()
    split = _split()
    ids, countries = [10, 11, 12, 13], ["JP"] * 4

    before = fit_params(raw, split, ids, countries, FEATURES)

    ubah = raw.copy()
    lo, _ = split.bounds("val")
    ubah[lo:] += 500.0                  # corrupt val and test completely
    after = fit_params(ubah, split, ids, countries, FEATURES)

    np.testing.assert_allclose(before.mean, after.mean, rtol=1e-6)
    np.testing.assert_allclose(before.std, after.std, rtol=1e-6)
    np.testing.assert_allclose(before.station_median, after.station_median, rtol=1e-6)


def test_normalised_train_near_zero_mean_unit_std():
    raw = _raw()
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, _ = apply_params(raw, params)
    lo, hi = split.bounds("train")
    assert values[lo:hi].mean() == pytest.approx(0.0, abs=0.05)
    assert values[lo:hi].std() == pytest.approx(1.0, abs=0.05)


def test_large_scale_feature_keeps_precision():
    """Regression: float32 accumulation of surface pressure shifts the mean.

    Values around 1e5 Pa summed in float32 lose so much precision that the
    normalised train mean drifts far from zero.
    """
    rng = np.random.default_rng(3)
    raw = rng.normal(99586.0, 1961.0, size=(4000, 60, 1)).astype(np.float32)
    index = pd.date_range("2024-10-01", periods=4000, freq="h", tz="UTC")
    split = chronological_split(index, (0.70, 0.15, 0.15))
    ids = list(range(60))

    params = fit_params(raw, split, ids, ["JP"] * 60, ["sp"])
    values, _ = apply_params(raw, params)

    lo, hi = split.bounds("train")
    assert values[lo:hi].mean() == pytest.approx(0.0, abs=1e-3)
    assert values[lo:hi].std() == pytest.approx(1.0, abs=1e-3)


def test_constant_feature_no_division_by_zero():
    raw = _raw()
    raw[:, :, 1] = 7.0
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, _ = apply_params(raw, params)
    assert np.isfinite(values).all()
    assert params.std[1] == 1.0


# --------------------------------------------------------------------------
# cyclic temporal features
# --------------------------------------------------------------------------

def test_cyclic_encoding_wraps_around():
    s0, c0 = cyclic_encode(np.array([0.0]), 24)
    s23, c23 = cyclic_encode(np.array([23.0]), 24)
    s1, c1 = cyclic_encode(np.array([1.0]), 24)
    dist = lambda a, b, c, d: np.hypot(a - c, b - d)[0]
    # hour 23 to hour 0 must be as close as hour 0 to hour 1
    assert dist(s23, c23, s0, c0) == pytest.approx(dist(s0, c0, s1, c1))


def test_temporal_features_have_six_columns():
    t = temporal_features(INDEX)
    assert t.shape == (len(INDEX), 6)
    assert np.abs(t).max() <= 1.0 + 1e-6


def test_wind_speed_from_u_and_v():
    assert wind_speed(np.array([3.0]), np.array([4.0]))[0] == pytest.approx(5.0)


# --------------------------------------------------------------------------
# sliding-window samples
# --------------------------------------------------------------------------

def _prepared() -> Prepared:
    raw = _raw()
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, mask = apply_params(raw, params)
    pm25 = raw[:, :, 0]
    return Prepared(
        values=values,
        mask=mask,
        temporal=temporal_features(INDEX),
        target=pm25.copy(),
        target_mask=~np.isnan(pm25),
        params=params,
    )


def test_input_tensor_shape():
    p = _prepared()
    starts = np.array([30, 31, 32])
    x = assemble_inputs(p, starts, input_hours=24)
    # 3 physical + 6 time + 3 mask
    assert x.shape == (3, 24, 4, 12)
    assert p.n_input_features == 12


def test_input_window_ends_at_t_without_future():
    p = _prepared()
    t = 50
    x = assemble_inputs(p, np.array([t]), input_hours=24)
    np.testing.assert_allclose(x[0, -1, :, :3], p.values[t])
    np.testing.assert_allclose(x[0, 0, :, :3], p.values[t - 23])


def test_time_features_same_for_all_stations():
    p = _prepared()
    x = assemble_inputs(p, np.array([40]), input_hours=24)
    time_feats = x[0, :, :, 3:9]
    for n in range(1, time_feats.shape[1]):
        np.testing.assert_allclose(time_feats[:, 0, :], time_feats[:, n, :])


def test_targets_taken_at_correct_horizons():
    p = _prepared()
    horizons = [1, 3, 6, 12, 24]
    t = 60
    y, y_mask = assemble_targets(p, np.array([t]), horizons)
    assert y.shape == (1, 4, 5) and y_mask.shape == (1, 4, 5)
    for k, h in enumerate(horizons):
        np.testing.assert_allclose(y[0, :, k], p.target[t + h])


def test_targets_never_imputed():
    raw = _raw()
    raw[70, 1, 0] = np.nan
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP"] * 4, FEATURES)
    values, mask = apply_params(raw, params)
    pm25 = raw[:, :, 0]
    p = Prepared(
        values=values, mask=mask, temporal=temporal_features(INDEX),
        target=pm25.copy(), target_mask=~np.isnan(pm25), params=params,
    )
    y, y_mask = assemble_targets(p, np.array([69]), [1])
    assert np.isnan(y[0, 1, 0])          # the target stays NaN, not the median
    assert not y_mask[0, 1, 0]           # and is marked invalid
    assert np.isfinite(values[70, 1, 0])  # while the input feature is filled


def test_parameters_round_trip(tmp_path):
    raw = _raw()
    split = _split()
    params = fit_params(raw, split, [10, 11, 12, 13], ["JP", "JP", "TH", "TH"], FEATURES)
    path = tmp_path / "params.npz"
    params.save(path)
    reloaded = PreprocessParams.load(path)

    assert reloaded.feature_order == params.feature_order
    assert reloaded.station_ids == params.station_ids
    np.testing.assert_allclose(reloaded.mean, params.mean)
    np.testing.assert_allclose(reloaded.station_median, params.station_median)
    assert set(reloaded.country_median) == {"JP", "TH"}
    np.testing.assert_allclose(reloaded.country_median["TH"], params.country_median["TH"])
