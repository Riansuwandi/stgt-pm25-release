"""Tests for the experiment tooling.

Covers on-device batch assembly, feature ablation, the notemporal variant,
trained baselines, run protection, bf16 precision, evaluation and bootstrap.
"""

import json

import numpy as np
import pandas as pd
import pytest

try:
    import torch
except (ImportError, OSError) as exc:  # torch may fail to load on some systems
    pytest.skip(f"torch could not be loaded: {exc}", allow_module_level=True)

from stgt.metrics import bootstrap_macro_mae_diff, macro_mae  # noqa: E402
from stgt.models import build_model  # noqa: E402
from stgt.models.stgt import STGTConfig, edges_from_adjacency  # noqa: E402
from stgt.preprocess import (  # noqa: E402
    FEATURE_SETS,
    Prepared,
    PreprocessParams,
    assemble_inputs,
    assemble_targets,
    feature_indices,
    temporal_features,
)
from stgt.split import chronological_split  # noqa: E402

FEATURES = ["pm25", "t2m", "d2m", "u10", "v10", "sp", "tp", "blh", "wind_speed"]
N_STATION, N_HOURS = 5, 400
INDEX = pd.date_range("2024-10-01", periods=N_HOURS, freq="h", tz="UTC")
SPLIT = chronological_split(INDEX, (0.70, 0.15, 0.15))


def _cfg(arch="stgt", variant="hybrid", features="full", **train_over):
    cfg = {
        "window": {"input_hours": 12, "horizons": [1, 3]},
        "split": {"ratios": [0.70, 0.15, 0.15]},
        "graph": {"variant": variant},
        "features": {"set": features},
        "model": {
            "arch": arch, "d_model": 16, "n_heads": 2, "n_spatial_blocks": 1,
            "n_temporal_blocks": 1, "dropout": 0.0, "edge_bias_beta": 1.0,
        },
        "train": {
            "batch_size": 4, "learning_rate": 1e-3, "weight_decay": 1e-4,
            "huber_delta": 1.0, "gradient_clip": 1.0,
            "max_epochs": 2, "early_stopping_patience": 15,
        },
    }
    cfg["train"].update(train_over)
    return cfg


def _prepared() -> Prepared:
    rng = np.random.default_rng(0)
    f = len(FEATURES)
    values = rng.normal(size=(N_HOURS, N_STATION, f)).astype(np.float32)
    mask = (rng.uniform(size=values.shape) > 0.2).astype(np.uint8)
    target = rng.normal(12.0, 5.0, size=(N_HOURS, N_STATION)).astype(np.float32)
    target[rng.uniform(size=target.shape) < 0.1] = np.nan
    params = PreprocessParams(
        feature_order=FEATURES,
        station_ids=list(range(100, 100 + N_STATION)),
        countries=["Japan", "Japan", "Japan", "Thailand", "Thailand"],
        station_median=np.zeros((N_STATION, f), dtype=np.float32),
        country_median={"Japan": np.zeros(f, np.float32), "Thailand": np.zeros(f, np.float32)},
        mean=np.r_[12.0, np.zeros(f - 1)].astype(np.float32),
        std=np.r_[5.0, np.ones(f - 1)].astype(np.float32),
    )
    return Prepared(
        values=values, mask=mask, temporal=temporal_features(INDEX),
        target=target, target_mask=~np.isnan(target), params=params,
    )


def _adjacency() -> np.ndarray:
    adj = np.zeros((N_STATION, N_STATION))
    for i in range(N_STATION):
        adj[i, (i + 1) % N_STATION] = adj[(i + 1) % N_STATION, i] = 0.7
    np.fill_diagonal(adj, 1.0)
    return adj


# --------------------------------------------------------------------------
# on-device batch assembly and feature ablation
# --------------------------------------------------------------------------

def test_device_assembly_matches_numpy():
    from stgt.train import DeviceData

    prep, cfg = _prepared(), _cfg()
    starts = np.array([20, 57, 100, 101])
    data = DeviceData(prep, cfg, "cpu")
    np.testing.assert_array_equal(
        data.inputs(starts).numpy(), assemble_inputs(prep, starts, 12)
    )
    y, m = data.targets(starts)
    y_np, m_np = assemble_targets(prep, starts, [1, 3])
    np.testing.assert_array_equal(y.numpy(), y_np)
    np.testing.assert_array_equal(m.numpy(), m_np)


@pytest.mark.parametrize("fset", sorted(FEATURE_SETS))
def test_feature_set_keeps_pm25_and_drops_its_group(fset):
    idx = feature_indices(FEATURES, fset)
    names = [FEATURES[i] for i in idx]
    assert names[0] == "pm25"
    if fset == "pm_only":
        assert names == ["pm25"]
    if fset == "no_wind":
        assert not {"u10", "v10", "wind_speed"} & set(names)
    if fset == "no_thermo":
        assert not {"t2m", "d2m", "sp", "blh"} & set(names)
    if fset == "no_precip":
        assert "tp" not in names and len(names) == len(FEATURES) - 1


def test_unknown_feature_set_rejected():
    with pytest.raises(ValueError, match="Unknown feature set"):
        feature_indices(FEATURES, "no_semua")


def test_feature_ablation_drops_feature_and_mask_channels():
    from stgt.train import DeviceData

    prep = _prepared()
    data = DeviceData(prep, _cfg(), "cpu", feature_set="no_wind")
    x = data.inputs(np.array([30]))
    keep = feature_indices(FEATURES, "no_wind")
    assert x.shape[-1] == data.n_features == 2 * len(keep) + 6
    # Feature channels and mask channels take the same columns from the data.
    np.testing.assert_array_equal(x[0, -1, :, : len(keep)].numpy(), prep.values[30][:, keep])
    np.testing.assert_array_equal(x[0, -1, :, -len(keep):].numpy(), prep.mask[30][:, keep])


def test_without_day_of_year_drops_two_doy_columns():
    from stgt.preprocess import TEMPORAL_FEATURES
    from stgt.train import DeviceData

    prep = _prepared()
    cfg = _cfg()
    cfg["features"]["temporal_cyclic"] = ["hour_of_day", "day_of_week"]
    data = DeviceData(prep, cfg, "cpu")
    assert data.temporal_names == ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
    x = data.inputs(np.array([40]))
    f = len(FEATURES)
    assert x.shape[-1] == data.n_features == 2 * f + 4
    keep = [TEMPORAL_FEATURES.index(c) for c in data.temporal_names]
    np.testing.assert_array_equal(x[0, -1, 0, f : f + 4].numpy(), prep.temporal[40, keep])


def test_unknown_temporal_feature_rejected():
    from stgt.preprocess import temporal_indices

    assert temporal_indices() == list(range(6))
    with pytest.raises(ValueError, match="Unknown temporal features"):
        temporal_indices(["month_of_year"])


def test_without_doy_trains_and_is_recorded(tmp_path):
    cfg = _cfg()
    cfg["features"]["temporal_cyclic"] = ["hour_of_day", "day_of_week"]
    _train(tmp_path, cfg, "nodoy", max_epochs=1)
    info = json.loads((tmp_path / "nodoy" / "config.json").read_text())
    assert info["features"]["temporal"] == ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]
    # Resuming with the full temporal feature set must be rejected.
    with pytest.raises(ValueError, match="features"):
        _train(tmp_path, _cfg(), "nodoy", max_epochs=2)


# --------------------------------------------------------------------------
# notemporal variant and baselines
# --------------------------------------------------------------------------

def _model_cfg(**kw):
    base = dict(n_features=24, n_horizons=2, d_model=16, n_heads=2,
                n_spatial_blocks=1, n_temporal_blocks=1, dropout=0.0, input_hours=12)
    base.update(kw)
    return STGTConfig(**base)


def test_notemporal_has_no_temporal_module_but_uses_full_history():
    torch.manual_seed(0)
    model = build_model(_model_cfg(variant="notemporal"))
    assert all(b.temporal is None for b in model.blocks)
    ei, ew = edges_from_adjacency(_adjacency())
    x = torch.randn(2, 12, N_STATION, 24)
    base = model(x, ei, ew)
    x2 = x.clone()
    x2[:, 0] += 5.0  # change the earliest hour only
    assert not torch.allclose(model(x2, ei, ew), base), "the early history must have an effect"


@pytest.mark.parametrize("arch", ["gru", "stgcn", "gcngru"])
def test_baselines_share_output_shape_and_gradients_flow(arch):
    torch.manual_seed(0)
    model = build_model(_model_cfg(arch=arch))
    ei, ew = edges_from_adjacency(_adjacency())
    x = torch.randn(3, 12, N_STATION, 24)
    out = model(x, ei, ew)
    assert out.shape == (3, N_STATION, 2)
    out.sum().backward()
    tanpa_grad = [n for n, p in model.named_parameters() if p.grad is None]
    assert not tanpa_grad, f"parameter tanpa gradien: {tanpa_grad}"
    assert model.use_graph == (arch != "gru")


@pytest.mark.parametrize("arch", ["stgcn", "gcngru"])
def test_gcn_root_adds_self_path_without_changing_default(arch):
    torch.manual_seed(0)
    plain = build_model(_model_cfg(arch=arch))
    rooted = build_model(_model_cfg(arch=arch, gcn_root=True))
    assert not any("root" in n for n, _ in plain.named_parameters())
    assert any("root" in n for n, _ in rooted.named_parameters())

    ei, ew = edges_from_adjacency(_adjacency())
    out = rooted(torch.randn(2, 12, N_STATION, 24), ei, ew)
    out.sum().backward()
    assert all(p.grad is not None for n, p in rooted.named_parameters() if "root" in n)


def test_gcn_root_read_from_config_and_off_by_default():
    cfg = {"window": {"input_hours": 24}, "graph": {}, "model": dict(
        arch="stgcn", d_model=16, n_heads=2, n_spatial_blocks=1, n_temporal_blocks=1,
        dropout=0.0, edge_bias_beta=1.0)}
    assert STGTConfig.from_dict(cfg, 24, 5).gcn_root is False
    cfg["model"]["gcn_root"] = True
    assert STGTConfig.from_dict(cfg, 24, 5).gcn_root is True


def test_graph_baseline_rejects_missing_edges():
    with pytest.raises(ValueError, match="edge_index"):
        build_model(_model_cfg(arch="stgcn"))(torch.randn(1, 12, N_STATION, 24))


def test_gcn_norm_symmetric():
    from stgt.models.baselines import gcn_norm

    adj = _adjacency()
    ei, ew = edges_from_adjacency(adj)
    norm = gcn_norm(ei, ew, N_STATION)
    dense = torch.zeros(N_STATION, N_STATION)
    dense[ei[1], ei[0]] = norm
    torch.testing.assert_close(dense, dense.T)
    deg = adj.sum(1)
    expect = adj / np.sqrt(np.outer(deg, deg))
    np.testing.assert_allclose(dense.numpy(), expect, rtol=1e-5)


def test_unknown_architecture_rejected():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model(_model_cfg(arch="lstm"))


# --------------------------------------------------------------------------
# end-to-end training for every architecture and precision
# --------------------------------------------------------------------------

def _train(tmp_path, cfg, name, **kw):
    import stgt.train as tr

    adj = _adjacency()
    return tr.train(
        _prepared(), SPLIT, cfg, adj, name=name, checkpoint_dir=tmp_path,
        val_limit=4, train_limit=8, save_every_steps=1, **kw,
    )


@pytest.mark.parametrize("arch,variant,features", [
    ("stgt", "notemporal", "full"),
    ("stgt", "nograph", "pm_only"),
    ("gru", "hybrid", "full"),
    ("stgcn", "hybrid", "no_thermo"),
    ("gcngru", "hybrid", "full"),
])
def test_every_scenario_trains(tmp_path, arch, variant, features):
    state = _train(tmp_path, _cfg(arch, variant, features), "r", max_epochs=1)
    assert state.epoch == 1 and np.isfinite(state.best_val)
    info = json.loads((tmp_path / "r" / "config.json").read_text())
    assert info["model"]["arch"] == arch
    assert info["features"]["set"] == features


def test_bf16_runs_with_finite_loss(tmp_path):
    state = _train(tmp_path, _cfg(), "bf", max_epochs=1, precision="bf16")
    assert np.isfinite(state.history[-1]["train_loss"])


def test_resume_with_different_config_rejected(tmp_path):
    _train(tmp_path, _cfg(features="full"), "x", max_epochs=1)
    with pytest.raises(ValueError, match="features"):
        _train(tmp_path, _cfg(features="no_wind"), "x", max_epochs=2)


def test_early_stopping_marks_run_finished(tmp_path, monkeypatch):
    import stgt.train as tr

    monkeypatch.setattr(
        tr, "evaluate_split",
        lambda *a, **k: {"mae": [9.0, 9.0], "rmse": [9.0, 9.0], "macro_mae": 9.0, "n_samples": 2},
    )
    cfg = _cfg(early_stopping_patience=1)
    st = _train(tmp_path, cfg, "es", max_epochs=10)
    assert st.finished and st.epoch == 2
    lagi = _train(tmp_path, cfg, "es", max_epochs=10)
    assert lagi.epoch == 2, "a run that stopped early must not be trained again"


# --------------------------------------------------------------------------
# bootstrap and evaluation
# --------------------------------------------------------------------------

def _pred_pair(seed=0):
    rng = np.random.default_rng(seed)
    y = rng.normal(20, 5, size=(240, 4, 3))
    mask = rng.uniform(size=y.shape) > 0.1
    good = y + rng.normal(0, 1, size=y.shape)
    bad = y + rng.normal(0, 3, size=y.shape)
    return y, good, bad, mask


def test_bootstrap_point_estimate_equals_macro_mae_difference():
    y, good, bad, mask = _pred_pair()
    r = bootstrap_macro_mae_diff(y, good, bad, mask, n_resamples=200)
    expect = macro_mae(y, good, mask) - macro_mae(y, bad, mask)
    assert r["macro_mae_diff"] == pytest.approx(expect, rel=1e-9)
    assert r["significant"] and r["ci_high"] < 0


def test_bootstrap_identical_models_not_significant():
    y, good, _, mask = _pred_pair()
    r = bootstrap_macro_mae_diff(y, good, good.copy(), mask, n_resamples=100)
    assert r["macro_mae_diff"] == 0.0 and not r["significant"]


def test_predictions_round_trip(tmp_path):
    from stgt.evaluate import load_predictions, save_predictions

    y, good, _, mask = _pred_pair()
    path = save_predictions(tmp_path / "p.npz", np.arange(240), good, mask)
    s, p, m = load_predictions(path)
    np.testing.assert_array_equal(s, np.arange(240))
    np.testing.assert_allclose(p, good.astype(np.float32))
    np.testing.assert_array_equal(m, mask)


def test_run_evaluation_seed_summary_and_comparison(tmp_path):
    """Full flow: train two seeds, evaluate, summarise, compare with persistence."""
    from stgt.evaluate import compare, evaluate_persistence, evaluate_run, summarize_runs

    res = tmp_path / "results"
    prep = _prepared()
    for seed in (0, 1):
        cfg = _cfg("stgt", "nograph")
        _train(tmp_path, cfg, f"ng_s{seed}", max_epochs=1, seed=seed)
        rep = evaluate_run(tmp_path / f"ng_s{seed}", prep, SPLIT, "val", root=res)
        assert set(rep.extra["per_country"]) == {"Japan", "Thailand"}
        assert rep.extra["high_pm"]["n_targets"] > 0
        assert (res / "stations" / f"ng_s{seed}_val.csv").exists()

    s = summarize_runs(["ng_s0", "ng_s1"], "val", res)
    assert s["n_runs"] == 2 and len(s["mae"]["mean"]) == 2

    evaluate_persistence(prep, SPLIT, "val", _cfg(), root=res)
    r = compare("ng_s0", "persistence", "val", prep, SPLIT, _cfg(),
                n_resamples=50, block_hours=6, root=res)
    assert np.isfinite(r["macro_mae_diff"]) and r["n_targets"] > 0
