"""Tests for the bilinear ERA5 interpolation.

This module deliberately depends on numpy only, so it runs even where pandas
or scipy cannot be loaded.
"""

import numpy as np
import pytest

from stgt.era5 import BilinearWeights

GRID_LAT = np.array([10.0, 10.25, 10.5, 10.75])
GRID_LON = np.array([100.0, 100.25, 100.5])


def _field(fn) -> np.ndarray:
    """Build a (1, n_lat, n_lon) array from a function f(lat, lon)."""
    lat = GRID_LAT[:, None]
    lon = GRID_LON[None, :]
    return fn(lat, lon)[None, :, :]


def test_grid_point_returned_unchanged():
    """A station exactly on a grid point must return that point's value."""
    grid = _field(lambda la, lo: la * 3.0 + lo)
    lat = np.array([10.25, 10.75])
    lon = np.array([100.5, 100.0])
    got = BilinearWeights(GRID_LAT, GRID_LON, lat, lon).apply(grid)
    expected = np.array([10.25 * 3.0 + 100.5, 10.75 * 3.0 + 100.0])
    np.testing.assert_allclose(got[0], expected, rtol=0, atol=1e-12)


def test_bilinear_field_reproduced_exactly():
    """Bilinear interpolation is exact for a field a + b*x + c*y + d*x*y."""
    fn = lambda la, lo: 2.0 + 3.0 * lo - 5.0 * la + 7.0 * la * lo
    grid = _field(fn)
    lat = np.array([10.1, 10.37, 10.6])
    lon = np.array([100.05, 100.4, 100.22])
    got = BilinearWeights(GRID_LAT, GRID_LON, lat, lon).apply(grid)
    np.testing.assert_allclose(got[0], fn(lat, lon), rtol=0, atol=1e-9)


def test_cell_centre_is_mean_of_four_corners():
    grid = _field(lambda la, lo: la * lo)
    lat = np.array([10.125])   # midway between 10.0 and 10.25
    lon = np.array([100.125])  # midway between 100.0 and 100.25
    got = BilinearWeights(GRID_LAT, GRID_LON, lat, lon).apply(grid)
    corners = [10.0 * 100.0, 10.0 * 100.25, 10.25 * 100.0, 10.25 * 100.25]
    assert got[0, 0] == pytest.approx(sum(corners) / 4.0)


def test_weights_sum_to_one():
    rng = np.random.default_rng(0)
    lat = rng.uniform(GRID_LAT[0], GRID_LAT[-1], 50)
    lon = rng.uniform(GRID_LON[0], GRID_LON[-1], 50)
    w = BilinearWeights(GRID_LAT, GRID_LON, lat, lon)
    total = w.w11 + w.w21 + w.w12 + w.w22
    np.testing.assert_allclose(total, np.ones(50), rtol=0, atol=1e-12)
    assert np.all(w.w11 >= 0) and np.all(w.w22 >= 0)


def test_station_outside_grid_becomes_nan():
    """Outside the grid the value is NaN, not silently extrapolated."""
    grid = _field(lambda la, lo: la + lo)
    lat = np.array([10.5, 9.9, 10.5, 10.5])
    lon = np.array([100.1, 100.1, 99.5, 100.9])
    got = BilinearWeights(GRID_LAT, GRID_LON, lat, lon).apply(grid)
    assert np.isfinite(got[0, 0])
    assert np.isnan(got[0, 1:]).all()


def test_all_timesteps_use_same_weights():
    base = _field(lambda la, lo: la + lo)
    grid = np.concatenate([base, base * 2.0, base * -1.0], axis=0)
    lat = np.array([10.3])
    lon = np.array([100.3])
    got = BilinearWeights(GRID_LAT, GRID_LON, lat, lon).apply(grid)
    assert got.shape == (3, 1)
    np.testing.assert_allclose(got[1, 0], got[0, 0] * 2.0, rtol=1e-12)
    np.testing.assert_allclose(got[2, 0], -got[0, 0], rtol=1e-12)


def test_grid_too_small_rejected():
    with pytest.raises(ValueError, match="at least two points"):
        BilinearWeights(np.array([10.0]), GRID_LON, np.array([10.0]), np.array([100.0]))
