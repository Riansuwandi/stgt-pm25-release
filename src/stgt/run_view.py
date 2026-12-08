"""Validation Macro-MAE and train loss per epoch: one diagram per tested variable.

Runs that test the same variable are drawn in one diagram, told apart by
colour and line pattern, with a legend below the plot. This module only reads
each run's ``log.jsonl`` (and the persistence result JSON for the phase 3
reference line), so it is safe to run while the queue is running.

Phase 3 uses three seeds per configuration, so one line is the mean curve of
the three seeds, up to the last epoch of the seed that stopped first.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .config import project_root

# Phase 2 reference run: initial hyperparameters with the graph selected in phase 1.
BASELINE_RUN = "grid_l025_s150_s0"
# Final phase 3 configuration, the reference in every diagram of that phase.
FINAL_GROUP = "stgt_hybrid"
SEEDS = (0, 1, 2)

BASELINE_COLOR = "#52514e"
# Fixed colour order; adjacent colours pass a colour-vision-deficiency check.
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")
# Line patterns also distinguish runs when printed in black and white.
LINESTYLES = (
    "-", (0, (5, 2)), (0, (1, 1.5)), (0, (5, 1.5, 1, 1.5)), (0, (3, 1, 3, 3)), (0, (8, 2, 1, 2, 1, 2)),
)
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"


# Diagram labels are defined in Indonesian (the thesis language); this table
# translates them for --lang en, the default.
EN_TEXT = {
    r"Bobot λ pada $\sigma_d$ = 100 km": r"Weight λ at $\sigma_d$ = 100 km",
    r"Bobot λ pada $\sigma_d$ = 150 km": r"Weight λ at $\sigma_d$ = 150 km",
    r"Skala jarak $\sigma_d$ pada λ = 0,25": r"Distance scale $\sigma_d$ at λ = 0.25",
    "Jumlah blok spasial dan temporal": "Number of spatial and temporal blocks",
    "Fitur hari dalam tahun": "Day-of-year feature",
    "STGT dan baseline (rata-rata 3 seed)": "STGT and baselines (mean of 3 seeds)",
    "Ablasi graph (rata-rata 3 seed)": "Graph ablation (mean of 3 seeds)",
    "Baseline graph: versi paper dan root (rata-rata 3 seed)":
        "Graph baselines: paper version and root (mean of 3 seeds)",
    "STGCN (versi paper)": "STGCN (paper version)",
    "T-GCN (versi paper)": "T-GCN (paper version)",
    "Ablasi fitur (rata-rata 3 seed)": "Feature ablation (mean of 3 seeds)",
    "λ = 0 (korelasi saja)": "λ = 0 (correlation only)",
    "λ = 0,25": "λ = 0.25",
    "λ = 0,5": "λ = 0.5",
    "λ = 0,75": "λ = 0.75",
    "λ = 1 (jarak saja)": "λ = 1 (distance only)",
    "2 spasial, 2 temporal (awal)": "2 spatial, 2 temporal (initial)",
    "1 spasial, 1 temporal": "1 spatial, 1 temporal",
    "1 spasial, 2 temporal": "1 spatial, 2 temporal",
    "2 spasial, 1 temporal": "2 spatial, 1 temporal",
    "0,001 (awal)": "0.001 (initial)",
    "0,0003": "0.0003",
    "0,1 (awal)": "0.1 (initial)",
    "0,3": "0.3",
    "0,0001 (awal)": "0.0001 (initial)",
    "0,01": "0.01",
    "Dengan day_of_year (awal)": "With day_of_year (initial)",
    "Tanpa day_of_year": "Without day_of_year",
    "Hybrid (λ = 0,25)": "Hybrid (λ = 0.25)",
    "Tanpa angin": "Without wind",
    "Tanpa termodinamika": "Without thermodynamics",
    "Tanpa presipitasi": "Without precipitation",
    "terbaik": "best",
    "akhir": "final",
    "tanpa pelatihan": "no training",
    "Titik: epoch terbaik tiap run": "Dot: best epoch of each run",
    "Titik: epoch terbaik validation (best.pt)": "Dot: best validation epoch (best.pt)",
    "Angka: rata-rata ± SD best.pt; titik: terendah kurva rata-rata":
        "Values: mean ± SD of best.pt; dot: lowest point of mean curve",
    "Titik: terendah kurva rata-rata validation": "Dot: lowest point of mean validation curve",
}


def tr(text: str, lang: str = "en") -> str:
    """Diagram text in the requested language."""
    return EN_TEXT.get(text, text) if lang == "en" else text


@dataclass(frozen=True)
class Metric:
    key: str  # column in log.jsonl
    ylabel: str
    suffix: str  # PNG file name suffix
    tick_digits: int
    step: float  # y-axis limits are rounded to a multiple of this


METRICS = {
    "val": Metric("val_macro_mae", "Val Macro-MAE (µg/m³)", "", 1, 0.1),
    "loss": Metric("train_loss", "Train loss (Huber, z-score)", "_loss", 2, 0.01),
}


@dataclass(frozen=True)
class Diagram:
    name: str
    title: str
    series: tuple[tuple[str, str], ...]  # (label, run name, or group name if seeded)
    baseline: str | None = None  # run drawn in a neutral colour
    seeded: bool = False  # True: series names are run groups {name}_s0, _s1, _s2
    reference: str | None = None  # model without a curve, drawn as a horizontal line


def _lambda_series(sigma: int) -> tuple[tuple[str, str], ...]:
    return (
        ("λ = 0 (korelasi saja)", "grid_l000_s0"),
        ("λ = 0,25", f"grid_l025_s{sigma}_s0"),
        ("λ = 0,5", f"grid_l050_s{sigma}_s0"),
        ("λ = 0,75", f"grid_l075_s{sigma}_s0"),
        ("λ = 1 (jarak saja)", f"grid_l100_s{sigma}_s0"),
    )


DIAGRAMS: dict[str, tuple[Diagram, ...]] = {
    "1": (
        Diagram("fase1_lambda_sigma100", r"Bobot λ pada $\sigma_d$ = 100 km", _lambda_series(100)),
        Diagram("fase1_lambda_sigma150", r"Bobot λ pada $\sigma_d$ = 150 km", _lambda_series(150)),
        Diagram(
            "fase1_sigma_lambda025",
            r"Skala jarak $\sigma_d$ pada λ = 0,25",
            ((r"$\sigma_d$ = 100 km", "grid_l025_s100_s0"), (r"$\sigma_d$ = 150 km", BASELINE_RUN)),
        ),
    ),
    "2": (
        Diagram(
            "fase2_jumlah_blok",
            "Jumlah blok spasial dan temporal",
            (
                ("2 spasial, 2 temporal (awal)", BASELINE_RUN),
                ("1 spasial, 1 temporal", "hp_s1t1_s0"),
                ("1 spasial, 2 temporal", "hp_s1t2_s0"),
                ("2 spasial, 1 temporal", "hp_s2t1_s0"),
            ),
            BASELINE_RUN,
        ),
        Diagram(
            "fase2_learning_rate",
            "Learning rate",
            (("0,001 (awal)", BASELINE_RUN), ("0,0003", "hp_lr3e4_s0")),
            BASELINE_RUN,
        ),
        Diagram(
            "fase2_dropout",
            "Dropout",
            (("0,1 (awal)", BASELINE_RUN), ("0,3", "hp_drop03_s0")),
            BASELINE_RUN,
        ),
        Diagram(
            "fase2_weight_decay",
            "Weight decay",
            (("0,0001 (awal)", BASELINE_RUN), ("0,01", "hp_wd1e2_s0")),
            BASELINE_RUN,
        ),
        Diagram(
            "fase2_day_of_year",
            "Fitur hari dalam tahun",
            (("Dengan day_of_year (awal)", BASELINE_RUN), ("Tanpa day_of_year", "hp_nodoy_s0")),
            BASELINE_RUN,
        ),
    ),
    "3": (
        Diagram(
            "fase3_baseline",
            "STGT dan baseline (rata-rata 3 seed)",
            (
                ("STGT Hybrid", FINAL_GROUP),
                ("Temporal Transformer", "stgt_nograph"),
                ("GRU", "gru"),
                ("STGCN-root", "stgcn_root"),
                ("T-GCN-root", "gcngru_root"),
            ),
            FINAL_GROUP,
            seeded=True,
            reference="persistence",
        ),
        Diagram(
            "fase3_baseline_gcn_root",
            "Baseline graph: versi paper dan root (rata-rata 3 seed)",
            (
                ("STGT Hybrid", FINAL_GROUP),
                ("STGCN (versi paper)", "stgcn"),
                ("STGCN-root", "stgcn_root"),
                ("T-GCN (versi paper)", "gcngru"),
                ("T-GCN-root", "gcngru_root"),
            ),
            FINAL_GROUP,
            seeded=True,
        ),
        Diagram(
            "fase3_ablasi_graph",
            "Ablasi graph (rata-rata 3 seed)",
            (
                ("Hybrid (λ = 0,25)", FINAL_GROUP),
                ("Geo (λ = 1)", "stgt_geo"),
                ("PM (λ = 0)", "stgt_pm"),
                ("NoGraph", "stgt_nograph"),
                ("NoEdgeBias", "stgt_noedgebias"),
                ("NoTemporal", "stgt_notemporal"),
            ),
            FINAL_GROUP,
            seeded=True,
        ),
        Diagram(
            "fase3_ablasi_fitur",
            "Ablasi fitur (rata-rata 3 seed)",
            (
                ("Full", FINAL_GROUP),
                ("PM only", "feat_pm_only"),
                ("Tanpa angin", "feat_no_wind"),
                ("Tanpa termodinamika", "feat_no_thermo"),
                ("Tanpa presipitasi", "feat_no_precip"),
            ),
            FINAL_GROUP,
            seeded=True,
        ),
    ),
}


def load_curve(run_dir: Path, key: str = "val_macro_mae") -> tuple[list[int], list[float]]:
    """Epochs and values of one ``log.jsonl`` column of one run."""
    lines = (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    return [r["epoch"] for r in rows], [r[key] for r in rows]


def best_point(epochs: list[int], values: list[float]) -> tuple[int, float]:
    """Epoch with the lowest val Macro-MAE, the same one ``best.pt`` keeps."""
    i = min(range(len(values)), key=values.__getitem__)
    return epochs[i], values[i]


def mean_curve(
    checkpoint_dir: Path, group: str, key: str = "val_macro_mae"
) -> tuple[list[int], list[float]]:
    """Mean curve across seeds, up to the last epoch of the seed that stopped first.

    Truncated so every point includes all seeds. Without truncation the line
    jumps at the epoch where one seed stops, because the averaged set changes.
    """
    curves = [load_curve(checkpoint_dir / f"{group}_s{s}", key) for s in SEEDS]
    n = min(len(epochs) for epochs, _ in curves)
    return curves[0][0][:n], [sum(values[i] for _, values in curves) / len(curves) for i in range(n)]


def seed_best(checkpoint_dir: Path, group: str) -> tuple[float, float]:
    """Mean and sample standard deviation of the ``best.pt`` values across seeds."""
    best = [min(load_curve(checkpoint_dir / f"{group}_s{s}")[1]) for s in SEEDS]
    mean = sum(best) / len(best)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in best) / (len(best) - 1))


def comma(value: float, digits: int = 3, lang: str = "en") -> str:
    """Number with a decimal point in English, or a decimal comma for lang="id"."""
    text = f"{value:.{digits}f}"
    return text if lang == "en" else text.replace(".", ",")


def _styles(diagram: Diagram) -> list[tuple[str, object]]:
    """Colour and line pattern of each series; the reference uses a neutral colour."""
    styles, slot = [], 0
    for _, run in diagram.series:
        if run == diagram.baseline:
            styles.append((BASELINE_COLOR, LINESTYLES[0]))
        else:
            styles.append((COLORS[slot], LINESTYLES[slot + (1 if diagram.baseline else 0)]))
            slot += 1
    return styles


def _legend_text(
    metric: Metric,
    label: str,
    epochs: list[int],
    values: list[float],
    best_epoch: int,
    stats: tuple[float, float] | None = None,
    lang: str = "en",
) -> str:
    """Legend entry of one series: best value for validation, final value for train loss."""
    label = tr(label, lang)
    if metric is METRICS["val"]:
        if stats:
            return f"{label}: {comma(stats[0], lang=lang)} ± {comma(stats[1], lang=lang)}"
        value = comma(values[epochs.index(best_epoch)], lang=lang)
        return f"{label}: {tr('terbaik', lang)} {value} (epoch {best_epoch})"
    return f"{label}: {tr('akhir', lang)} {comma(values[-1], lang=lang)} (epoch {epochs[-1]})"


def plot_diagram(
    diagram: Diagram,
    curves: dict[str, tuple[list[int], list[float]]],
    best_epochs: dict[str, int],
    metric: Metric,
    out: Path,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    stats: dict[str, tuple[float, float]] | None = None,
    reference: tuple[str, float] | None = None,
    lang: str = "en",
) -> Path:
    """Draw one diagram with its legend below and save it as PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    rc = {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Segoe UI",
        "mathtext.it": "Segoe UI:italic",
        "mathtext.bf": "Segoe UI:bold",
    }
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
        handles = []
        for (label, run), (color, style) in zip(diagram.series, _styles(diagram)):
            epochs, values = curves[run]
            best_epoch = best_epochs[run]
            line, = ax.plot(
                epochs, values, color=color, linestyle=style, linewidth=1.6,
                label=_legend_text(metric, label, epochs, values, best_epoch, (stats or {}).get(run), lang),
                zorder=2,
            )
            ax.plot(
                best_epoch, values[epochs.index(best_epoch)], marker="o", markersize=7, color=color,
                markeredgecolor="white", markeredgewidth=1.2, linestyle="none", zorder=3,
            )
            handles.append(line)
        if reference and metric is METRICS["val"]:
            name, value = reference
            handles.append(ax.axhline(
                value, color=INK, linewidth=1.0, linestyle=(0, (2, 2)), zorder=1,
                label=f"{name} ({tr('tanpa pelatihan', lang)}): {comma(value, lang=lang)}",
            ))
        if diagram.seeded:
            marker_label = (
                "Angka: rata-rata ± SD best.pt; titik: terendah kurva rata-rata"
                if metric is METRICS["val"] else "Titik: terendah kurva rata-rata validation"
            )
        else:
            marker_label = (
                "Titik: epoch terbaik tiap run" if metric is METRICS["val"]
                else "Titik: epoch terbaik validation (best.pt)"
            )
        handles.append(Line2D(
            [], [], marker="o", markersize=7, color=BASELINE_COLOR, markeredgecolor="white",
            markeredgewidth=1.2, linestyle="none", label=tr(marker_label, lang),
        ))

        ax.set_title(tr(diagram.title, lang), loc="left", color=INK, fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", color=INK_SECONDARY)
        ax.set_ylabel(metric.ylabel, color=INK_SECONDARY)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: comma(v, metric.tick_digits, lang)))
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_SECONDARY, length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)

        fig.legend(
            handles=handles, loc="outside lower center", ncols=2, frameon=False,
            fontsize=9, labelcolor=INK_SECONDARY, handlelength=3.2,
        )
        fig.savefig(out, dpi=200, facecolor="white")
        plt.close(fig)
    return out


def _stem(name: str, lang: str) -> str:
    """Diagram file name in the requested language."""
    if lang != "en":
        return name
    return name.replace("fase", "phase").replace("jumlah_blok", "block_count").replace(
        "ablasi_graph", "graph_ablation"
    ).replace("ablasi_fitur", "feature_ablation")


def plot_phase(
    fase: str,
    checkpoint_dir: str | Path,
    out_dir: str | Path | None = None,
    metric_name: str = "val",
    lang: str = "en",
) -> list[Path]:
    """Draw every diagram of one phase with the same axis scale across diagrams."""
    diagrams = DIAGRAMS[fase]
    metric = METRICS[metric_name]
    root = Path(checkpoint_dir)
    seeded = {run: d.seeded for d in diagrams for _, run in d.series}

    def curve(run: str, key: str) -> tuple[list[int], list[float]]:
        return mean_curve(root, run, key) if seeded[run] else load_curve(root / run, key)

    curves = {run: curve(run, metric.key) for run in seeded}
    # The dot in every diagram marks the best.pt epoch, chosen on validation.
    best_epochs = {run: best_point(*curve(run, METRICS["val"].key))[0] for run in seeded}
    stats = {run: seed_best(root, run) for run, s in seeded.items() if s}

    # Evaluation results sit next to the run folder (see the Colab notebook).
    references = {
        d.reference: json.loads(
            (root.parent / "results" / f"{d.reference}_val.json").read_text(encoding="utf-8")
        )["macro_mae"]
        for d in diagrams if d.reference and metric is METRICS["val"]
    }

    values = [v for _, vs in curves.values() for v in vs] + list(references.values())
    # Same scale so line heights can be compared across diagrams.
    ylim = (
        math.floor(min(values) / metric.step) * metric.step,
        math.ceil(max(values) / metric.step) * metric.step,
    )
    xlim = (1, max(e for es, _ in curves.values() for e in es))

    target = Path(out_dir) if out_dir else project_root() / "artifacts" / "figures"
    target.mkdir(parents=True, exist_ok=True)
    return [
        plot_diagram(
            d, curves, best_epochs, metric, target / f"{_stem(d.name, lang)}{metric.suffix}.png", xlim, ylim,
            stats,
            (d.reference.capitalize(), references[d.reference]) if d.reference in references else None,
            lang,
        )
        for d in diagrams
    ]
