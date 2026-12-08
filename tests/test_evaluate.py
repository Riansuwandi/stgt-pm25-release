"""Tests for evaluation reporting."""

import json

import numpy as np
import pytest

from stgt.evaluate import Report, evaluate_predictions

HORIZONS = [1, 3, 6, 12, 24]


def _perfect(shape=(4, 3, 5)):
    rng = np.random.default_rng(0)
    y = rng.normal(20.0, 8.0, size=shape)
    return y, y.copy(), np.ones(shape, dtype=bool)


def test_perfect_prediction_scores_zero():
    y, p, m = _perfect()
    r = evaluate_predictions(y, p, m, "test", "val", HORIZONS)
    assert r.macro_mae == pytest.approx(0.0)
    assert all(v == pytest.approx(0.0) for v in r.rmse)


def test_macro_mae_is_mean_of_horizon_mae():
    """Macro-MAE is the mean of the per-horizon MAE values."""
    y, p, m = _perfect()
    p = p + np.arange(1, 6, dtype=float)      # constant error per horizon
    r = evaluate_predictions(y, p, m, "test", "val", HORIZONS)
    np.testing.assert_allclose(r.mae, [1.0, 2.0, 3.0, 4.0, 5.0], rtol=1e-9)
    assert r.macro_mae == pytest.approx(3.0)


def test_masked_targets_excluded():
    y, p, m = _perfect()
    p[:, 0, :] += 1000.0        # station 0 is predicted badly
    m[:, 0, :] = False          # but all of its targets are invalid
    r = evaluate_predictions(y, p, m, "test", "val", HORIZONS)
    assert r.macro_mae == pytest.approx(0.0)
    assert r.n_targets_evaluated == 4 * 2 * 5
    assert r.n_targets_total == 4 * 3 * 5


def test_shape_mismatch_rejected():
    y, p, m = _perfect()
    with pytest.raises(ValueError, match="Shape mismatch"):
        evaluate_predictions(y, p[:, :2], m, "test", "val", HORIZONS)


def test_report_saved_as_json(tmp_path):
    y, p, m = _perfect()
    r = evaluate_predictions(y, p, m, "persistence", "val", HORIZONS)
    path = r.save(tmp_path)
    assert path.name == "persistence_val.json"

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["unit"] == "ug/m3"
    assert data["horizons_hours"] == HORIZONS
    assert data["macro_mae"] == pytest.approx(r.macro_mae)
    assert len(data["mae"]) == len(HORIZONS)


def test_table_lists_every_horizon_and_macro_mae():
    y, p, m = _perfect()
    table = evaluate_predictions(y, p, m, "test", "val", HORIZONS).to_table()
    for h in HORIZONS:
        assert f"{h} h" in table
    assert "Macro-MAE" in table


def test_horizon_without_valid_targets_is_nan():
    y, p, m = _perfect()
    m[:, :, 2] = False
    r = evaluate_predictions(y, p, m, "test", "val", HORIZONS)
    assert np.isnan(r.mae[2])
    assert np.isnan(r.macro_mae)   # propagates, so it is visible rather than hidden
