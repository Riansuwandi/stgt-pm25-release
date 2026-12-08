"""Training of STGT and the trained baselines.

The loop is designed to be stopped and resumed. Checkpoints are written
periodically within an epoch, not only at its end, so a session cut off by a
Colab runtime limit loses only the work since the last checkpoint rather than
the whole epoch.

The batch order of each epoch comes from a random generator seeded with the
epoch number, so the same order can be rebuilt on resume and batches already
processed can be skipped exactly.

All preprocessed tensors (about 0.7 GB) are moved to the device once at the
start, and each batch is assembled by indexing directly on the device.
Assembling batches with numpy on the CPU and copying them to the GPU at every
step would leave the GPU waiting more than computing.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import project_root
from .metrics import per_horizon
from .models import build_model
from .models.stgt import STGTConfig, edges_from_adjacency, masked_huber_sum
from .preprocess import (
    TEMPORAL_FEATURES,
    Prepared,
    feature_indices,
    subset_starts,
    temporal_indices,
)
from .split import Split

PRECISIONS = ("fp32", "tf32", "bf16")

# config.json keys that must match for a run to be resumed. Resuming a
# checkpoint with another graph, feature set or architecture would produce a
# mixed model that represents no configuration at all.
_IDENTITY_KEYS = ("model", "features", "graph_tag", "seed", "precision", "batch_size")


@dataclass
class TrainState:
    """All training progress that must survive an interrupted session."""

    epoch: int = 0
    step_in_epoch: int = 0
    global_step: int = 0
    best_val: float = float("inf")
    best_epoch: int = -1
    epochs_no_improve: int = 0
    seconds_elapsed: float = 0.0
    # Recorded so `stgt status` can report progress without guessing the
    # configuration. Defaults keep checkpoints without these fields loadable.
    n_batches: int = 0
    batch_size: int = 0
    max_epochs: int = 0
    finished: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)


def run_dir(name: str) -> Path:
    return project_root() / "artifacts" / "checkpoints" / name


def resolve_run_dir(name: str, checkpoint_dir: str | Path | None = None) -> Path:
    """Folder of one run; ``checkpoint_dir`` points it outside the repo (e.g. Drive)."""
    return Path(checkpoint_dir) / name if checkpoint_dir else run_dir(name)


def _display(path: Path) -> str:
    """Short path inside the repo, unchanged outside it.

    The checkpoint folder may live outside the repo, for example on Google
    Drive when running on Colab, so paths cannot be assumed to be relative.
    """
    try:
        return str(path.relative_to(project_root()))
    except ValueError:
        return str(path)


def _batches(order: np.ndarray, batch_size: int) -> list[np.ndarray]:
    return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]


def _epoch_order(n: int, epoch: int, seed: int) -> np.ndarray:
    """Sample order of one epoch, reproducible when resuming."""
    return np.random.default_rng(seed * 100_003 + epoch).permutation(n)


# --------------------------------------------------------------------------
# precision
# --------------------------------------------------------------------------

def configure_precision(precision: str, device: torch.device) -> None:
    """Set matmul precision. ``tf32`` and ``bf16`` only matter on Ampere+ GPUs.

    Precision changes results slightly, so it must be the same for every run
    being compared, baselines included.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Unknown precision {precision!r}; choose from {PRECISIONS}")
    if device.type == "cuda":
        tf32 = precision in ("tf32", "bf16")
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32


def _autocast(precision: str, device: torch.device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
    )


# --------------------------------------------------------------------------
# data on the device
# --------------------------------------------------------------------------

class DeviceData:
    """Preprocessed tensors kept on the device and assembled per batch.

    The channel layout matches ``preprocess.assemble_inputs`` exactly: the
    selected physical features, the temporal features, then the masks of the
    selected physical features. Feature selection for the feature ablation
    happens here, so there is a single preprocessing output.
    """

    def __init__(
        self,
        prepared: Prepared,
        cfg: dict[str, Any],
        device: torch.device | str = "cpu",
        feature_set: str = "full",
    ):
        device = torch.device(device)
        p = prepared.params
        idx = feature_indices(p.feature_order, feature_set)
        full = idx == list(range(prepared.values.shape[2]))
        tnames = cfg.get("features", {}).get("temporal_cyclic")
        tidx = temporal_indices(tnames)

        def put(a: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(a)).to(device)

        self.device = device
        self.feature_set = feature_set
        self.feature_names = [p.feature_order[i] for i in idx]
        self.values = put(prepared.values if full else prepared.values[:, :, idx])
        self.mask = put(prepared.mask if full else prepared.mask[:, :, idx])
        self.temporal_names = [TEMPORAL_FEATURES[i] for i in tidx]
        self.temporal = put(prepared.temporal[:, tidx])
        self.target = put(prepared.target)
        self.target_mask = put(prepared.target_mask)
        win = cfg["window"]
        self.input_hours = int(win["input_hours"])
        self.offsets = torch.arange(-self.input_hours + 1, 1, device=device)
        self.horizons = torch.as_tensor(list(win["horizons"]), device=device)
        self.pm25_mean = p.pm25_mean
        self.pm25_std = p.pm25_std
        self.n_features = 2 * len(idx) + len(tidx)

    def _rows(self, starts: np.ndarray, offsets: torch.Tensor) -> torch.Tensor:
        s = torch.as_tensor(np.asarray(starts, dtype=np.int64), device=self.device)
        return s[:, None] + offsets[None, :]

    def inputs(self, starts: np.ndarray) -> torch.Tensor:
        """(B, input_hours, N, F), ready for the model."""
        rows = self._rows(starts, self.offsets)
        values = self.values[rows]
        mask = self.mask[rows].float()
        temporal = self.temporal[rows]
        temporal = temporal[:, :, None, :].expand(-1, -1, values.shape[2], -1)
        return torch.cat([values, temporal, mask], dim=-1)

    def targets(self, starts: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """PM2.5 targets in original units and their validity, shape (B, N, H)."""
        rows = self._rows(starts, self.horizons)
        return (
            self.target[rows].permute(0, 2, 1),
            self.target_mask[rows].permute(0, 2, 1),
        )


def _forward_batch(
    model: torch.nn.Module,
    data: DeviceData,
    starts: np.ndarray,
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None,
    precision: str = "fp32",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble one batch and run the model. Targets are returned normalised.

    Predictions are always returned in float32 so the loss and metrics are not
    computed in bf16.
    """
    x = data.inputs(starts)
    y, mask = data.targets(starts)
    y_norm = (y - data.pm25_mean) / data.pm25_std
    with _autocast(precision, data.device):
        pred = model(x, edge_index, edge_weight)
    return pred.float(), y_norm, mask


@torch.no_grad()
def predict_split(
    model: torch.nn.Module,
    data: DeviceData,
    starts: np.ndarray,
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None,
    batch_size: int = 8,
    precision: str = "fp32",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predictions (ug/m3), original targets and target mask, each (S, N, H)."""
    model.eval()
    preds, trues, masks = [], [], []
    for batch in _batches(starts, batch_size):
        pred, _, mask = _forward_batch(model, data, batch, edge_index, edge_weight, precision)
        y, _ = data.targets(batch)
        # Predictions are converted back to the original unit before scoring.
        preds.append((pred * data.pm25_std + data.pm25_mean).cpu().numpy())
        trues.append(y.cpu().numpy())
        masks.append(mask.cpu().numpy())
    return np.concatenate(preds), np.concatenate(trues), np.concatenate(masks)


def evaluate_split(
    model: torch.nn.Module,
    data: DeviceData,
    split: Split,
    subset: str,
    cfg: dict[str, Any],
    edge_index: torch.Tensor | None,
    edge_weight: torch.Tensor | None,
    limit: int | None = None,
    batch_size: int = 8,
    precision: str = "fp32",
) -> dict[str, Any]:
    """Compute MAE/RMSE per horizon on one partition, in ug/m3."""
    starts_all = subset_starts(split, subset, cfg)
    if limit is not None and limit < len(starts_all):
        # Sample evenly across the partition, not the first N. Taking from the
        # front would cover only the first few days, so early stopping would
        # depend on a single slice of the season.
        starts_all = starts_all[np.linspace(0, len(starts_all) - 1, limit).astype(int)]

    y_pred, y_true, mask = predict_split(
        model, data, starts_all, edge_index, edge_weight, batch_size, precision
    )
    scores = per_horizon(y_true, y_pred, mask)
    return {
        "mae": [float(v) for v in scores["mae"]],
        "rmse": [float(v) for v in scores["rmse"]],
        "macro_mae": float(np.mean(scores["mae"])),
        "n_samples": int(len(starts_all)),
    }


# --------------------------------------------------------------------------
# checkpoint
# --------------------------------------------------------------------------

def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    state: TrainState,
    model_cfg: STGTConfig,
) -> None:
    """Write the checkpoint atomically so it is not corrupted if the process dies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "state": asdict(state),
            "model_cfg": asdict(model_cfg),
            "torch_rng": torch.get_rng_state(),
        },
        tmp,
    )
    tmp.replace(path)


def load_checkpoint(
    path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> TrainState:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(blob["model"])
    if optimizer is not None and blob.get("optimizer"):
        optimizer.load_state_dict(blob["optimizer"])
    if blob.get("torch_rng") is not None:
        torch.set_rng_state(blob["torch_rng"].to(torch.uint8).cpu())
    return TrainState(**blob["state"])


def _check_same_run(stored: dict[str, Any], current: dict[str, Any], out: Path) -> None:
    """Refuse to resume a run with a different configuration."""
    for key in _IDENTITY_KEYS:
        if key not in stored or key not in current:
            continue  # key not present in this config.json
        a, b = stored[key], current[key]
        if isinstance(a, dict) and isinstance(b, dict):
            beda = {k for k in a.keys() & b.keys() if a[k] != b[k]}
        else:
            beda = set() if a == b else {key}
        if beda:
            raise ValueError(
                f"The checkpoint in {_display(out)} was created with a different {key} "
                f"({', '.join(sorted(map(str, beda)))}). Use another --name, "
                "or --restart to overwrite this run."
            )


# --------------------------------------------------------------------------
# training loop
# --------------------------------------------------------------------------

def train(
    prepared: Prepared,
    split: Split,
    cfg: dict[str, Any],
    adjacency: np.ndarray | None,
    name: str = "stgt",
    seed: int = 0,
    max_epochs: int | None = None,
    max_minutes: float | None = None,
    save_every_steps: int = 50,
    val_limit: int | None = None,
    train_limit: int | None = None,
    batch_size: int | None = None,
    grad_accum: int = 1,
    device: str = "cpu",
    resume: bool = True,
    checkpoint_dir: str | Path | None = None,
    precision: str = "fp32",
) -> TrainState:
    """Train a model with periodic checkpoints and early stopping.

    The architecture is chosen with ``cfg["model"]["arch"]``, the graph variant
    with ``cfg["graph"]["variant"]`` and the feature set with
    ``cfg["features"]["set"]``.

    ``max_minutes`` stops training cleanly once the time budget is used up,
    instead of killing the process. The last checkpoint is still written, so
    the next call resumes from that point.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    configure_precision(precision, dev)
    tcfg = cfg["train"]
    # The effective batch size follows the configuration. If GPU memory is
    # insufficient, the batch is split into micro-batches whose gradients are
    # accumulated, so each optimisation step is equivalent to a full batch.
    effective_batch = batch_size or tcfg["batch_size"]
    if grad_accum < 1:
        raise ValueError("grad_accum must be at least 1")
    if effective_batch % grad_accum:
        raise ValueError(
            f"effective batch {effective_batch} must be divisible by grad_accum {grad_accum}"
        )
    micro_batch = effective_batch // grad_accum
    batch_size = effective_batch
    max_epochs = max_epochs if max_epochs is not None else tcfg["max_epochs"]
    patience = tcfg["early_stopping_patience"]

    feature_set = cfg.get("features", {}).get("set", "full")
    data = DeviceData(prepared, cfg, dev, feature_set)
    model_cfg = STGTConfig.from_dict(cfg, data.n_features, len(cfg["window"]["horizons"]))
    model = build_model(model_cfg).to(dev)

    edge_index = edge_weight = None
    if model.use_graph:
        if adjacency is None:
            raise ValueError("This model needs an adjacency; run `stgt build-graph`.")
        edge_index, edge_weight = edges_from_adjacency(adjacency)
        edge_index, edge_weight = edge_index.to(dev), edge_weight.to(dev)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tcfg["learning_rate"], weight_decay=tcfg["weight_decay"]
    )

    out = resolve_run_dir(name, checkpoint_dir)
    out.mkdir(parents=True, exist_ok=True)
    last_path, best_path = out / "last.pt", out / "best.pt"
    log_path = out / "log.jsonl"
    config_path = out / "config.json"

    # The full effective configuration is saved, so `stgt evaluate --run` can
    # rebuild the model, graph and feature set without guessing.
    run_info = {
        "name": name,
        "model": asdict(model_cfg),
        "train": tcfg,
        "seed": seed,
        "precision": precision,
        "batch_size": batch_size,
        "features": {
            "set": feature_set,
            "physical": data.feature_names,
            "temporal": data.temporal_names,
        },
        "graph_tag": cfg["graph"].get("tag") if model.use_graph else None,
        "cfg": cfg,
    }

    state = TrainState()
    if resume and last_path.exists():
        if config_path.exists():
            stored = json.loads(config_path.read_text(encoding="utf-8"))
            _check_same_run(stored, json.loads(json.dumps(run_info)), out)
        state = load_checkpoint(last_path, model, optimizer)
        if state.step_in_epoch and state.batch_size and state.batch_size != batch_size:
            raise ValueError(
                f"The checkpoint stopped mid-epoch with batch {state.batch_size}; "
                f"resuming with batch {batch_size} would break the sample order."
            )
        print(
            f"Resuming from epoch {state.epoch}, step {state.step_in_epoch}, "
            f"best val Macro-MAE {state.best_val:.4f}"
        )
    else:
        config_path.write_text(json.dumps(run_info, indent=2), encoding="utf-8")
        if log_path.exists():
            log_path.unlink()  # --restart: do not mix in the old log
        print(f"Starting new training run: {_display(out)}")

    if state.finished:
        print("This run already finished by early stopping. Nothing to train.")
        return state

    state.batch_size = batch_size
    state.max_epochs = max_epochs

    starts_train = subset_starts(split, "train", cfg)
    if train_limit is not None:
        starts_train = starts_train[:train_limit]
    n_train = len(starts_train)
    n_batches = int(np.ceil(n_train / batch_size))
    state.n_batches = n_batches

    print(
        f"Architecture {model_cfg.arch} | variant {model_cfg.variant} | features {feature_set} "
        f"| graph {run_info['graph_tag']} | precision {precision}\n"
        f"Model {model.n_parameters():,} parameters | {n_train:,} train samples "
        f"| batch {batch_size} (micro {micro_batch}) | {n_batches} steps/epoch\n"
    )

    budget = None if max_minutes is None else max_minutes * 60.0
    # session_start measures this session's time budget and is never reset;
    # last_accounted only marks where cumulative time across sessions was
    # last added. Merging the two would make the budget unreachable, because
    # every checkpoint would restart the count from zero.
    session_start = time.time()
    last_accounted = session_start
    stop_reason = "max epochs reached"

    def _over_budget() -> bool:
        return budget is not None and (time.time() - session_start) >= budget

    def _account() -> None:
        nonlocal last_accounted
        now = time.time()
        state.seconds_elapsed += now - last_accounted
        last_accounted = now

    for epoch in range(state.epoch, max_epochs):
        order = _epoch_order(n_train, epoch, seed)
        batches = _batches(order, batch_size)
        model.train()
        epoch_loss, epoch_seen = 0.0, 0
        steps_this_session = 0
        t_epoch = time.time()

        for k, idx in enumerate(batches):
            if k < state.step_in_epoch:
                continue  # already done in a previous session

            optimizer.zero_grad()
            loss_sum = 0.0
            mask_sum = 0.0
            for micro in _batches(idx, micro_batch):
                pred, y_norm, mask = _forward_batch(
                    model, data, starts_train[micro], edge_index, edge_weight, precision
                )
                ls, ms = masked_huber_sum(
                    pred, y_norm, mask, delta=tcfg["huber_delta"]
                )
                # Backward on the numerator only; the gradient is divided by
                # the total number of valid targets once all micro-batches are
                # done, so the result equals that of a full batch exactly.
                ls.backward()
                loss_sum += float(ls.detach())
                mask_sum += float(ms)

            if mask_sum > 0:
                for prm in model.parameters():
                    if prm.grad is not None:
                        prm.grad /= mask_sum
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["gradient_clip"])
            optimizer.step()

            loss = loss_sum / max(mask_sum, 1.0)
            epoch_loss += loss * len(idx)
            epoch_seen += len(idx)
            state.step_in_epoch = k + 1
            state.global_step += 1
            steps_this_session += 1

            done = k + 1
            rate = (time.time() - t_epoch) / steps_this_session
            print(
                f"\repoch {epoch + 1}/{max_epochs}  step {done}/{n_batches}  "
                f"loss {epoch_loss / max(epoch_seen, 1):.4f}  "
                f"{rate:.2f} s/step  ~{rate * (n_batches - done) / 60:.0f} m left",
                end="",
                flush=True,
            )

            if save_every_steps and state.global_step % save_every_steps == 0:
                _account()
                save_checkpoint(last_path, model, optimizer, state, model_cfg)

            if _over_budget():
                stop_reason = "time budget used up"
                _account()
                save_checkpoint(last_path, model, optimizer, state, model_cfg)
                print(f"\n\n{stop_reason}; checkpoint saved mid-epoch "
                      f"{epoch + 1} at step {state.step_in_epoch}.")
                return state

        # end of epoch
        t_val = time.time()
        val = evaluate_split(
            model, data, split, "val", cfg, edge_index, edge_weight,
            limit=val_limit, batch_size=max(1, batch_size // 2), precision=precision,
        )
        state.epoch = epoch + 1
        state.step_in_epoch = 0
        _account()

        improved = val["macro_mae"] < state.best_val - 1e-6
        if improved:
            state.best_val = val["macro_mae"]
            state.best_epoch = state.epoch
            state.epochs_no_improve = 0
            save_checkpoint(best_path, model, optimizer, state, model_cfg)
        else:
            state.epochs_no_improve += 1

        record = {
            "epoch": state.epoch,
            "train_loss": epoch_loss / max(epoch_seen, 1),
            "val_macro_mae": val["macro_mae"],
            "val_mae": val["mae"],
            "val_rmse": val["rmse"],
            "epochs_no_improve": state.epochs_no_improve,
            "seconds_elapsed": state.seconds_elapsed,
            "seconds_val": time.time() - t_val,
        }
        state.history.append(record)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

        # Only early stopping marks a run as permanently finished. The epoch
        # limit can be raised in a later call, and an exhausted time budget
        # means the run can still be resumed.
        stop = state.epochs_no_improve >= patience
        if stop:
            stop_reason = f"early stopping after {patience} epochs without improvement"
        state.finished = stop
        save_checkpoint(last_path, model, optimizer, state, model_cfg)

        # Clear the progress line written with a carriage return.
        print("\r" + " " * 100, end="\r")
        print(
            f"epoch {state.epoch}/{max_epochs}  loss {record['train_loss']:.4f}  "
            f"val Macro-MAE {val['macro_mae']:.4f}"
            f"{'  <- best' if improved else f'  (no improvement {state.epochs_no_improve})'}"
            f"  {(time.time() - t_epoch) / 60:.1f} m",
            flush=True,
        )

        if stop:
            break
        if _over_budget():
            stop_reason = "time budget used up"
            break

    print(f"\n{stop_reason}. Best: epoch {state.best_epoch}, "
          f"val Macro-MAE {state.best_val:.4f} ug/m3")
    return state


def status(name: str, run: Path | None = None) -> str:
    """Progress summary of one run, read from its checkpoint and log.

    Kept separate from the training loop so it can be called from another
    terminal while training runs, without disturbing it.
    """
    run = run or run_dir(name)
    last = run / "last.pt"
    if not last.exists():
        if not run.exists():
            return f"Run {name!r} not found in {_display(run)}."
        return (
            f"Run {name!r} has started but has not written its first checkpoint.\n"
            f"The first checkpoint appears after --save-every steps."
        )

    blob = torch.load(last, map_location="cpu", weights_only=False)
    st = TrainState(**blob["state"])

    age = time.time() - last.stat().st_mtime
    if st.finished or (st.max_epochs and st.epoch >= st.max_epochs):
        hidup = "FINISHED"
    else:
        hidup = "running" if age < 900 else "apparently stopped"

    lines = [
        f"Run        : {name}   ({_display(run)})",
        f"Status     : {hidup}, last checkpoint {age / 60:.0f} minutes ago",
    ]
    if st.max_epochs:
        lines.append(f"Epochs     : {st.epoch}/{st.max_epochs} done")
    else:
        lines.append(f"Epochs     : {st.epoch} done")

    if st.n_batches:
        pct = 100.0 * st.step_in_epoch / st.n_batches
        lines.append(
            f"This epoch : step {st.step_in_epoch}/{st.n_batches} ({pct:.0f}%)"
            f"   batch {st.batch_size}"
        )
    lines.append(f"Time       : {st.seconds_elapsed / 3600:.1f} h cumulative")

    if st.best_epoch > 0:
        lines.append(
            f"Best       : epoch {st.best_epoch}, val Macro-MAE "
            f"{st.best_val:.4f} ug/m3   (no improvement for {st.epochs_no_improve} epochs)"
        )
    else:
        lines.append("Best       : no epoch finished yet")

    log = run / "log.jsonl"
    if log.exists():
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x]
        if rows:
            lines += ["", f"{'epoch':>6} {'train loss':>11} {'val Macro-MAE':>14}"]
            for r in rows[-10:]:
                lines.append(
                    f"{r['epoch']:>6} {r['train_loss']:>11.4f} {r['val_macro_mae']:>14.4f}"
                )
    return "\n".join(lines)
