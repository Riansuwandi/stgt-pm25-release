import numpy as np

from stgt.metrics import macro_mae, mae, paired_block_bootstrap, per_horizon, rmse


def test_mae_and_rmse_without_error():
    y = np.array([1.0, 2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0


def test_nan_targets_ignored():
    y_true = np.array([1.0, np.nan, 3.0])
    y_pred = np.array([2.0, 100.0, 4.0])
    assert mae(y_true, y_pred) == 1.0


def test_macro_mae_mean_over_horizons():
    y_true = np.zeros((10, 2))
    y_pred = np.stack([np.ones((10,)), np.full((10,), 3.0)], axis=1)
    assert per_horizon(y_true, y_pred)["mae"] == [1.0, 3.0]
    assert macro_mae(y_true, y_pred) == 2.0


def test_bootstrap_detects_real_difference():
    rng = np.random.default_rng(0)
    err_a = rng.normal(5.0, 0.5, size=2400)
    err_b = rng.normal(8.0, 0.5, size=2400)
    out = paired_block_bootstrap(err_a, err_b, block_hours=24, n_resamples=300)
    assert out["mean_diff"] < 0          # model A has the smaller error
    assert out["significant"] is True


def test_bootstrap_identical_series_not_significant():
    rng = np.random.default_rng(1)
    err = rng.normal(5.0, 1.0, size=2400)
    out = paired_block_bootstrap(err, err.copy(), block_hours=24, n_resamples=300)
    assert out["significant"] is False
