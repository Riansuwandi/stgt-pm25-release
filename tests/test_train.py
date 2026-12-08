"""Tests for the training loop.

The focus is on stopping and resuming, which decides whether training is safe
on a runtime that can be disconnected.
"""

import numpy as np
import pandas as pd
import pytest

try:
    import torch
except (ImportError, OSError) as exc:
    pytest.skip(f"torch could not be loaded: {exc}", allow_module_level=True)

from stgt.preprocess import (  # noqa: E402
    Prepared,
    PreprocessParams,
    temporal_features,
)
from stgt.split import chronological_split  # noqa: E402
from stgt.train import (  # noqa: E402
    TrainState,
    _epoch_order,
    load_checkpoint,
    save_checkpoint,
    train,
)
from stgt.models.stgt import STGT, STGTConfig  # noqa: E402

N_STATION, N_HOURS, N_PHYS = 5, 400, 3
INDEX = pd.date_range("2024-10-01", periods=N_HOURS, freq="h", tz="UTC")


def _cfg(**over):
    cfg = {
        "window": {"input_hours": 6, "horizons": [1, 3]},
        "split": {"ratios": [0.70, 0.15, 0.15]},
        "graph": {"variant": "hybrid"},
        "model": {
            "d_model": 16, "n_heads": 2, "n_spatial_blocks": 1,
            "n_temporal_blocks": 1, "dropout": 0.0, "edge_bias_beta": 1.0,
        },
        "train": {
            "batch_size": 2, "learning_rate": 1e-3, "weight_decay": 1e-4,
            "huber_delta": 1.0, "gradient_clip": 1.0,
            "max_epochs": 3, "early_stopping_patience": 15,
        },
    }
    cfg["train"].update(over)
    return cfg


def _prepared() -> Prepared:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(N_HOURS, N_STATION, N_PHYS)).astype(np.float32)
    target = rng.normal(12.0, 5.0, size=(N_HOURS, N_STATION)).astype(np.float32)
    params = PreprocessParams(
        feature_order=["pm25", "a", "b"],
        station_ids=list(range(N_STATION)),
        countries=["JP"] * N_STATION,
        station_median=np.zeros((N_STATION, N_PHYS), dtype=np.float32),
        country_median={"JP": np.zeros(N_PHYS, dtype=np.float32)},
        mean=np.array([12.0, 0.0, 0.0], dtype=np.float32),
        std=np.array([5.0, 1.0, 1.0], dtype=np.float32),
    )
    return Prepared(
        values=values,
        mask=np.ones_like(values, dtype=np.uint8),
        temporal=temporal_features(INDEX),
        target=target,
        target_mask=np.ones_like(target, dtype=bool),
        params=params,
    )


def _adjacency() -> np.ndarray:
    adj = np.zeros((N_STATION, N_STATION), dtype=np.float64)
    for i in range(N_STATION):
        adj[i, (i + 1) % N_STATION] = 0.8
        adj[i, (i - 1) % N_STATION] = 0.8
    np.fill_diagonal(adj, 1.0)
    return adj


# --------------------------------------------------------------------------
# epoch order
# --------------------------------------------------------------------------

def test_epoch_order_reproducible():
    """Required so that resuming can skip batches already processed."""
    a = _epoch_order(50, epoch=3, seed=7)
    b = _epoch_order(50, epoch=3, seed=7)
    np.testing.assert_array_equal(a, b)


def test_order_differs_across_epochs_and_seeds():
    assert not np.array_equal(_epoch_order(50, 3, 7), _epoch_order(50, 4, 7))
    assert not np.array_equal(_epoch_order(50, 3, 7), _epoch_order(50, 3, 8))


def test_order_is_full_permutation():
    order = _epoch_order(50, 1, 0)
    np.testing.assert_array_equal(np.sort(order), np.arange(50))


# --------------------------------------------------------------------------
# checkpoints
# --------------------------------------------------------------------------

def test_checkpoint_restores_weights_and_state(tmp_path):
    cfg = _cfg()
    mc = STGTConfig(n_features=15, n_horizons=2, d_model=16, n_heads=2,
                    n_spatial_blocks=1, n_temporal_blocks=1, dropout=0.0)
    model = STGT(mc)
    opt = torch.optim.AdamW(model.parameters())
    state = TrainState(epoch=4, step_in_epoch=7, global_step=99,
                       best_val=3.25, best_epoch=3, epochs_no_improve=1)

    path = tmp_path / "last.pt"
    save_checkpoint(path, model, opt, state, mc)

    lain = STGT(mc)
    # Make sure the weights really differ before loading.
    assert not torch.allclose(
        next(iter(model.parameters())), next(iter(lain.parameters()))
    )

    pulih = load_checkpoint(path, lain, torch.optim.AdamW(lain.parameters()))
    for a, b in zip(model.parameters(), lain.parameters()):
        torch.testing.assert_close(a, b)
    assert pulih.epoch == 4 and pulih.step_in_epoch == 7
    assert pulih.global_step == 99 and pulih.best_epoch == 3
    assert pulih.best_val == pytest.approx(3.25)


def test_checkpoint_written_atomically(tmp_path):
    """No temporary file may be left behind."""
    mc = STGTConfig(n_features=15, n_horizons=2, d_model=16, n_heads=2,
                    n_spatial_blocks=1, n_temporal_blocks=1, dropout=0.0)
    model = STGT(mc)
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, torch.optim.AdamW(model.parameters()), TrainState(), mc)
    assert path.exists()
    assert not list(tmp_path.glob("*.tmp"))


# --------------------------------------------------------------------------
# stopping and resuming
# --------------------------------------------------------------------------

def _train(name, tmp_path, monkeypatch, **kw):
    import stgt.train as tr

    monkeypatch.setattr(tr, "run_dir", lambda n: tmp_path / n)
    cfg = _cfg()
    split = chronological_split(INDEX, (0.70, 0.15, 0.15))
    return tr.train(
        _prepared(), split, cfg, _adjacency(), name=name,
        val_limit=2, train_limit=8, save_every_steps=1, **kw
    )


def test_training_writes_checkpoint_and_log(tmp_path, monkeypatch):
    state = _train("a", tmp_path, monkeypatch, max_epochs=2)
    run = tmp_path / "a"
    assert (run / "last.pt").exists()
    assert (run / "best.pt").exists()
    assert (run / "config.json").exists()
    assert len(run.joinpath("log.jsonl").read_text().strip().splitlines()) == 2
    assert state.epoch == 2


def test_resume_does_not_repeat_epochs(tmp_path, monkeypatch):
    """The second session resumes instead of starting from zero."""
    first = _train("b", tmp_path, monkeypatch, max_epochs=1)
    assert first.epoch == 1

    second = _train("b", tmp_path, monkeypatch, max_epochs=3)
    assert second.epoch == 3
    # History grows to three rows in total instead of restarting.
    lines = (tmp_path / "b" / "log.jsonl").read_text().strip().splitlines()
    assert [__import__("json").loads(x)["epoch"] for x in lines] == [1, 2, 3]


def test_restart_ignores_checkpoint(tmp_path, monkeypatch):
    _train("c", tmp_path, monkeypatch, max_epochs=2)
    fresh = _train("c", tmp_path, monkeypatch, max_epochs=1, resume=False)
    assert fresh.epoch == 1


def test_time_budget_stops_training(tmp_path, monkeypatch):
    """A zero budget must stop at the first step, not be ignored."""
    state = _train("d", tmp_path, monkeypatch, max_epochs=5, max_minutes=0.0)
    assert state.epoch == 0
    assert state.step_in_epoch >= 1
    assert (tmp_path / "d" / "last.pt").exists()


def test_early_stopping_after_patience(tmp_path, monkeypatch):
    import stgt.train as tr

    monkeypatch.setattr(tr, "run_dir", lambda n: tmp_path / n)
    # Validation never improves, so patience is certainly reached.
    monkeypatch.setattr(
        tr, "evaluate_split",
        lambda *a, **k: {"mae": [9.0, 9.0], "rmse": [9.0, 9.0],
                         "macro_mae": 9.0, "n_samples": 2},
    )
    cfg = _cfg(early_stopping_patience=2)
    split = chronological_split(INDEX, (0.70, 0.15, 0.15))
    state = tr.train(
        _prepared(), split, cfg, _adjacency(), name="e",
        val_limit=2, train_limit=4, save_every_steps=0, max_epochs=20,
    )
    # Epoch 1 is the best, followed by two epochs without improvement.
    assert state.epoch == 3
    assert state.epochs_no_improve == 2


# --------------------------------------------------------------------------
# gradient accumulation
# --------------------------------------------------------------------------

def _grads_after_one_step(tmp_path, monkeypatch, grad_accum):
    """Gradients after one optimisation step, from the same initial state."""
    import stgt.train as tr

    monkeypatch.setattr(tr, "run_dir", lambda n: tmp_path / f"{n}{grad_accum}")
    cfg = _cfg()
    split = chronological_split(INDEX, (0.70, 0.15, 0.15))
    captured = {}

    asli = tr.save_checkpoint

    def spy(path, model, optimizer, state, model_cfg):
        if "grad" not in captured:
            captured["grad"] = [
                p.grad.clone() for p in model.parameters() if p.grad is not None
            ]
        return asli(path, model, optimizer, state, model_cfg)

    monkeypatch.setattr(tr, "save_checkpoint", spy)
    tr.train(
        _prepared(), split, cfg, _adjacency(), name="g", seed=0,
        val_limit=2, train_limit=8, batch_size=8, grad_accum=grad_accum,
        save_every_steps=1, max_epochs=1,
    )
    return captured["grad"]


def test_gradient_accumulation_matches_full_batch(tmp_path, monkeypatch):
    """A batch of 8 must give the same gradient as 4 micro-batches of 2."""
    penuh = _grads_after_one_step(tmp_path, monkeypatch, grad_accum=1)
    pecah = _grads_after_one_step(tmp_path, monkeypatch, grad_accum=4)
    assert len(penuh) == len(pecah)
    for a, b in zip(penuh, pecah):
        torch.testing.assert_close(a, b, rtol=2e-4, atol=2e-6)


def test_indivisible_batch_rejected(tmp_path, monkeypatch):
    import stgt.train as tr

    monkeypatch.setattr(tr, "run_dir", lambda n: tmp_path / n)
    split = chronological_split(INDEX, (0.70, 0.15, 0.15))
    with pytest.raises(ValueError, match="must be divisible"):
        tr.train(_prepared(), split, _cfg(), _adjacency(), name="x",
                 batch_size=10, grad_accum=4, max_epochs=1, train_limit=4)
