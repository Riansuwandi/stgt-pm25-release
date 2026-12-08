"""Model evaluation.

Metrics are reported per horizon (MAE and RMSE) together with Macro-MAE, in
the original unit of micrograms per cubic metre. Targets that do not come
from an observation are excluded through the target mask.

Besides the aggregate numbers, each evaluation writes:

* a per-country breakdown, because the aggregate is weighted by station count
  and Japan dominates;
* a per-station breakdown (CSV);
* performance on high PM2.5, with a percentile threshold from the train partition;
* a prediction file, so model comparisons (bootstrap) and aggregation across
  seeds do not need to run the model again.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import project_root
from .metrics import bootstrap_macro_mae_diff, per_horizon
from .models.baselines import persistence
from .preprocess import Prepared, assemble_targets, subset_starts
from .split import Split

HIGH_PM_PERCENTILE = 90.0


def results_dir(root: str | Path | None = None) -> Path:
    return Path(root) if root else project_root() / "artifacts" / "results"


@dataclass
class Report:
    """Evaluation result of one model on one partition."""

    model: str
    subset: str
    horizons: list[int]
    mae: list[float]
    rmse: list[float]
    macro_mae: float
    n_samples: int
    n_targets_evaluated: int
    n_targets_total: int
    extra: dict[str, Any] = field(default_factory=dict)

    def to_table(self) -> str:
        lines = [f"{'horizon':>9} {'MAE':>9} {'RMSE':>9}"]
        for h, a, b in zip(self.horizons, self.mae, self.rmse):
            lines.append(f"{h:>7} h {a:9.3f} {b:9.3f}")
        lines.append(f"{'Macro-MAE':>9} {self.macro_mae:9.3f}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "subset": self.subset,
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "unit": "ug/m3",
            "horizons_hours": self.horizons,
            "mae": self.mae,
            "rmse": self.rmse,
            "macro_mae": self.macro_mae,
            "n_samples": self.n_samples,
            "n_targets_evaluated": self.n_targets_evaluated,
            "n_targets_total": self.n_targets_total,
            **self.extra,
        }

    def save(self, out: Path | None = None) -> Path:
        out = out or results_dir()
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.model}_{self.subset}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    model: str,
    subset: str,
    horizons: list[int],
    extra: dict[str, Any] | None = None,
) -> Report:
    """Compute MAE, RMSE and Macro-MAE from predictions already in ug/m3.

    All arrays have shape (n_samples, n_stations, n_horizons).
    """
    if not (y_true.shape == y_pred.shape == mask.shape):
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape}, "
            f"y_pred {y_pred.shape}, mask {mask.shape}"
        )
    scores = per_horizon(y_true, y_pred, mask)
    return Report(
        model=model,
        subset=subset,
        horizons=list(horizons),
        mae=[float(v) for v in scores["mae"]],
        rmse=[float(v) for v in scores["rmse"]],
        macro_mae=float(np.mean(scores["mae"])),
        n_samples=int(y_true.shape[0]),
        n_targets_evaluated=int(mask.sum()),
        n_targets_total=int(mask.size),
        extra=extra or {},
    )


# --------------------------------------------------------------------------
# per-country, per-station and high-PM2.5 breakdowns
# --------------------------------------------------------------------------

def _scores(y_true, y_pred, mask) -> dict[str, Any]:
    s = per_horizon(y_true, y_pred, mask)
    return {
        "mae": [float(v) for v in s["mae"]],
        "rmse": [float(v) for v in s["rmse"]],
        "macro_mae": float(np.nanmean(s["mae"])) if mask.any() else float("nan"),
        "n_targets": int(mask.sum()),
    }


def high_pm_threshold(prepared: Prepared, split: Split, q: float = HIGH_PM_PERCENTILE) -> float:
    """High-PM2.5 threshold: the q-th percentile of valid train targets.

    Computed from train so the threshold does not depend on the evaluated
    partition. Hold-out data carry the frozen threshold from the original
    train partition and use that value.
    """
    if prepared.fixed_high_pm is not None:
        return float(prepared.fixed_high_pm)
    lo, hi = split.bounds("train")
    train = prepared.target[lo:hi][prepared.target_mask[lo:hi]]
    return float(np.percentile(train, q))


def breakdown(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    countries: list[str],
    high_threshold: float,
) -> dict[str, Any]:
    """Metrics per country and under high PM2.5."""
    country_arr = np.asarray(countries)
    per_country = {}
    for c in sorted(set(countries)):
        sel = country_arr == c
        per_country[c] = {
            "n_stations": int(sel.sum()),
            **_scores(y_true[:, sel], y_pred[:, sel], mask[:, sel]),
        }
    high = mask & (np.nan_to_num(y_true, nan=-np.inf) >= high_threshold)
    return {
        "per_country": per_country,
        "high_pm": {
            "threshold_ug_m3": high_threshold,
            "definition": f"target >= train PM2.5 percentile {HIGH_PM_PERCENTILE:g}",
            **_scores(y_true, y_pred, high),
        },
    }


def write_station_csv(
    path: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    station_ids: list[int],
    countries: list[str],
    horizons: list[int],
) -> Path:
    """MAE per station per horizon, with each station's Macro-MAE."""
    m = mask.astype(bool) & ~np.isnan(y_true)
    err = np.abs(y_pred - np.nan_to_num(y_true)) * m
    count = m.sum(axis=0)                                   # (N, H)
    with np.errstate(invalid="ignore", divide="ignore"):
        mae = err.sum(axis=0) / count                       # (N, H)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["location_id", "country", *[f"mae_h{h}" for h in horizons],
                    "macro_mae", "n_targets"])
        for i, (sid, c) in enumerate(zip(station_ids, countries)):
            row = mae[i]
            macro = np.nanmean(row) if np.isfinite(row).any() else np.nan
            w.writerow([sid, c, *[f"{v:.4f}" for v in row], f"{macro:.4f}", int(count[i].sum())])
    return path


# --------------------------------------------------------------------------
# prediction files
# --------------------------------------------------------------------------

def predictions_path(name: str, subset: str, root: str | Path | None = None) -> Path:
    return results_dir(root) / "predictions" / f"{name}_{subset}.npz"


def save_predictions(
    path: Path, starts: np.ndarray, y_pred: np.ndarray, mask: np.ndarray
) -> Path:
    """Save predictions (float32) and their evaluation mask (bit-packed)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        starts=starts.astype(np.int64),
        y_pred=y_pred.astype(np.float32),
        mask=np.packbits(mask.astype(bool).ravel()),
        shape=np.asarray(mask.shape),
    )
    return path


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = np.load(path)
    shape = tuple(int(v) for v in z["shape"])
    mask = np.unpackbits(z["mask"], count=int(np.prod(shape))).astype(bool).reshape(shape)
    return z["starts"], z["y_pred"], mask


def finalize(
    name: str,
    subset: str,
    starts: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    mask: np.ndarray,
    prepared: Prepared,
    split: Split,
    horizons: list[int],
    extra: dict[str, Any] | None = None,
    root: str | Path | None = None,
) -> tuple[Report, dict[str, Path]]:
    """Compute every report of one evaluation and write all its files."""
    p = prepared.params
    report = evaluate_predictions(
        y_true, y_pred, mask, name, subset, horizons,
        extra={
            **(extra or {}),
            **breakdown(y_true, y_pred, mask, p.countries, high_pm_threshold(prepared, split)),
        },
    )
    out = results_dir(root)
    paths = {
        "json": report.save(out),
        "stations": write_station_csv(
            out / "stations" / f"{name}_{subset}.csv",
            y_true, y_pred, mask, p.station_ids, p.countries, horizons,
        ),
        "predictions": save_predictions(
            predictions_path(name, subset, root), starts, y_pred, mask
        ),
    }
    return report, paths


# --------------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------------

def evaluate_persistence(
    prepared: Prepared,
    split: Split,
    subset: str,
    cfg: dict[str, Any],
    root: str | Path | None = None,
) -> Report:
    """Persistence baseline: every horizon equals the last observation.

    The last input hour sometimes has no valid observation. Persistence cannot
    predict such samples, so they are excluded through the mask instead of
    being filled with an imputed value; the baseline is thus neither helped
    nor hurt by artificial values. When compared with another model, the
    bootstrap uses the intersection of both masks.
    """
    horizons = list(cfg["window"]["horizons"])
    starts = subset_starts(split, subset, cfg)
    y_true, target_mask = assemble_targets(prepared, starts, horizons)

    last_obs = prepared.target[starts]                  # (S, N) original units
    observed = ~np.isnan(last_obs)
    y_pred = persistence(np.nan_to_num(last_obs), len(horizons))
    mask = target_mask & observed[:, :, None]

    report, _ = finalize(
        "persistence", subset, starts, y_true, y_pred, mask, prepared, split, horizons,
        extra={"n_inputs_without_last_observation": int((~observed).sum())},
        root=root,
    )
    return report


MODELS = {"persistence": evaluate_persistence}


# --------------------------------------------------------------------------
# trained runs
# --------------------------------------------------------------------------

def evaluate_run(
    run: Path,
    prepared: Prepared,
    split: Split,
    subset: str,
    device: str = "cpu",
    batch_size: int = 8,
    root: str | Path | None = None,
    checkpoint: str = "best.pt",
) -> Report:
    """Evaluate the best checkpoint of one run on a full partition.

    The model, graph, feature set and precision are rebuilt from that run's
    ``config.json``, not from the current configuration, so the evaluation
    always matches how the run was trained.
    """
    import torch

    from .graph_view import load_adjacency
    from .models import build_model
    from .models.stgt import STGTConfig, edges_from_adjacency
    from .train import DeviceData, configure_precision, predict_split

    info = json.loads((run / "config.json").read_text(encoding="utf-8"))
    cfg = info["cfg"]
    dev = torch.device(device)
    precision = info.get("precision", "fp32")
    configure_precision(precision, dev)

    blob = torch.load(run / checkpoint, map_location="cpu", weights_only=False)
    model_cfg = STGTConfig(**blob["model_cfg"])
    model = build_model(model_cfg)
    model.load_state_dict(blob["model"])
    model.to(dev)

    edge_index = edge_weight = None
    graph_tag = info.get("graph_tag")
    if model.use_graph:
        adj, meta = load_adjacency(graph_tag)
        built = cfg["graph"].get("built", {})
        for key in ("lambda_geo", "sigma_d_km", "n_edges"):
            if key in built and not np.isclose(built[key], meta[key]):
                raise ValueError(
                    f"Graph {graph_tag!r} on disk differs from the one used in training "
                    f"({key}: {meta[key]} vs {built[key]}). Rebuild the same graph."
                )
        edge_index, edge_weight = edges_from_adjacency(adj)
        edge_index, edge_weight = edge_index.to(dev), edge_weight.to(dev)

    data = DeviceData(prepared, cfg, dev, info["features"]["set"])
    starts = subset_starts(split, subset, cfg)
    y_pred, y_true, mask = predict_split(
        model, data, starts, edge_index, edge_weight, batch_size, precision
    )
    state = blob["state"]
    report, _ = finalize(
        info["name"], subset, starts, y_true, y_pred, mask, prepared, split,
        list(cfg["window"]["horizons"]),
        extra={
            "run": info["name"],
            "arch": model_cfg.arch,
            "variant": model_cfg.variant,
            "features": info["features"]["set"],
            "graph_tag": graph_tag,
            "seed": info["seed"],
            "precision": precision,
            "checkpoint": checkpoint,
            "best_epoch": state["best_epoch"],
            "epochs_trained": state["epoch"],
        },
        root=root,
    )
    return report


# --------------------------------------------------------------------------
# seed aggregation and comparison
# --------------------------------------------------------------------------

def summarize_runs(
    names: list[str], subset: str, root: str | Path | None = None
) -> dict[str, Any]:
    """Mean and standard deviation across seeds."""
    reports = []
    for n in names:
        path = results_dir(root) / f"{n}_{subset}.json"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run `stgt evaluate --run {n}` first.")
        reports.append(json.loads(path.read_text(encoding="utf-8")))

    def stat(key_fn) -> dict[str, Any]:
        v = np.array([key_fn(r) for r in reports], dtype=np.float64)
        # ddof=1: sample standard deviation across seeds.
        std = v.std(axis=0, ddof=1) if len(v) > 1 else np.zeros_like(v[0])
        return {"mean": np.round(v.mean(axis=0), 4).tolist(), "std": np.round(std, 4).tolist()}

    out = {
        "runs": names,
        "subset": subset,
        "n_runs": len(names),
        "horizons_hours": reports[0]["horizons_hours"],
        "mae": stat(lambda r: r["mae"]),
        "rmse": stat(lambda r: r["rmse"]),
        "macro_mae": stat(lambda r: r["macro_mae"]),
        "high_pm_macro_mae": stat(lambda r: r["high_pm"]["macro_mae"]),
        "per_country_macro_mae": {
            c: stat(lambda r, c=c: r["per_country"][c]["macro_mae"])
            for c in reports[0]["per_country"]
        },
    }
    return out


def compare(
    name_a: str,
    name_b: str,
    subset: str,
    prepared: Prepared,
    split: Split,
    cfg: dict[str, Any],
    block_hours: int = 24,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    root: str | Path | None = None,
) -> dict[str, Any]:
    """Paired block bootstrap of the Macro-MAE difference of model A versus model B."""
    sa, pa, ma = load_predictions(predictions_path(name_a, subset, root))
    sb, pb, mb = load_predictions(predictions_path(name_b, subset, root))
    if not np.array_equal(sa, sb):
        raise ValueError("The two prediction files do not cover the same samples")
    y_true, _ = assemble_targets(prepared, sa, list(cfg["window"]["horizons"]))
    result = bootstrap_macro_mae_diff(
        y_true, pa, pb, ma & mb,
        block_hours=block_hours, n_resamples=n_resamples, confidence=confidence,
    )
    return {"a": name_a, "b": name_b, "subset": subset, **result}
