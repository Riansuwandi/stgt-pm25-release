"""Command-line interface.

    stgt check-data          inspect the dataset bundle and print a summary
    stgt extract-era5        bilinear interpolation of the ERA5 grid to stations
    stgt split               show partition bounds and sample counts
    stgt build-graph         build adjacency matrices and save them to artifacts/
    stgt show-graph          inspect a graph: parameters, degree, PNG map
    stgt show-era5           inspect the bilinear ERA5 extraction
    stgt preprocess          imputation, normalisation and temporal features
    stgt train               train STGT or a baseline; can be stopped and resumed
    stgt status              progress of a running training job
    stgt evaluate            MAE, RMSE, Macro-MAE per horizon, country and station
    stgt holdout-build       build the hold-out period data and run its checks
    stgt summarize           mean and standard deviation across seeds
    stgt compare             paired block bootstrap of two models
    stgt queue               several runs in parallel from a plan file (Colab)
    stgt plot-runs           val Macro-MAE and train loss curves, one diagram per variable
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

import numpy as np

from .config import load_config, project_root
from .data import hourly_index, load_bundle, to_wide
from .era5 import ERA5_VARS
from .graph import build_adjacency
from .models import ARCHITECTURES
from .preprocess import FEATURE_SETS
from .split import build_split, buffer_hours, window_starts


def apply_overrides(cfg: dict, items: list[str] | None) -> dict:
    """Apply ``--set section.key=value``; the value is parsed as YAML.

    Used for hyperparameter tuning without copying the configuration file,
    e.g. ``--set model.n_spatial_blocks=1``. The key must already exist, so a
    typo cannot silently create a new key that nothing reads.
    """
    import yaml

    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--set must have the form section.key=value, got {item!r}")
        *parents, leaf = key.split(".")
        node = cfg
        for part in parents:
            if part not in node or not isinstance(node[part], dict):
                raise SystemExit(f"--set: section {part!r} is not in the configuration")
            node = node[part]
        if leaf not in node:
            raise SystemExit(f"--set: key {key!r} is not in the configuration")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def _load(args: argparse.Namespace) -> dict:
    return apply_overrides(load_config(args.config), getattr(args, "overrides", None))


def cmd_check_data(args: argparse.Namespace) -> int:
    cfg = _load(args)
    bundle = load_bundle(cfg, require_era5=False)
    index = hourly_index(cfg)
    print(f"Bundle          : {bundle.root}")
    print(f"Stations        : {len(bundle.station_ids)}")
    print(bundle.stations["country"].value_counts().to_string())
    print(f"PM2.5 rows      : {len(bundle.pm25):,}")
    print(f"Hours in period : {len(index):,} ({index[0]} .. {index[-1]})")
    print(f"ERA5 per station: {'available' if bundle.era5 is not None else 'MISSING'}")
    return 0


def cmd_extract_era5(args: argparse.Namespace) -> int:
    from .era5 import extract

    cfg = _load(args)
    bundle = load_bundle(cfg, require_era5=False)
    print(f"Stations        : {len(bundle.station_ids)}")
    print("Bilinear interpolation of the ERA5 grid to station points\n")
    extract(cfg, bundle.stations, overwrite=args.overwrite)
    return 0


def cmd_split(args: argparse.Namespace) -> int:
    cfg = _load(args)
    index = hourly_index(cfg)
    split = build_split(cfg, index)
    win = cfg["window"]
    print(split.describe().to_string(index=False))
    print(f"\nBuffer          : {buffer_hours(win['input_hours'], win['horizons'])} hours")
    for subset in ("train", "val", "test"):
        n = len(window_starts(split, subset, win["input_hours"], win["horizons"]))
        print(f"Samples {subset:<5}   : {n:,}")
    return 0


def grid_tag(lam: float, sigma_d: float) -> str:
    """Graph name in the lambda x sigma_d selection grid."""
    if lam == 0.0:
        return "grid_l000"  # lambda 0 does not depend on sigma_d
    return f"grid_l{round(lam * 100):03d}_s{round(sigma_d):d}"


def cmd_build_graph(args: argparse.Namespace) -> int:
    from .graph_view import save_adjacency

    cfg = _load(args)
    g = cfg["graph"]
    if args.variant:
        g["variant"] = args.variant
    bundle = load_bundle(cfg, require_era5=False)
    index = hourly_index(cfg)
    split = build_split(cfg, index)
    ids = bundle.station_ids

    stations = bundle.stations.set_index("location_id").loc[ids]
    lat = stations["latitude"].to_numpy(dtype=np.float64)
    lon = stations["longitude"].to_numpy(dtype=np.float64)

    # (tag, lambda, sigma_d) entries built by this call.
    if args.grid:
        if args.variant or args.tag or args.lam is not None or args.sigma_d is not None:
            print("--grid cannot be combined with --variant/--tag/--lambda/--sigma-d",
                  file=sys.stderr)
            return 1
        grid = g["grid"]
        jobs = []
        for lam in grid["lambda"]:
            for sigma in grid["sigma_d"]:
                tag = grid_tag(float(lam), float(sigma))
                if tag not in [j[0] for j in jobs]:
                    jobs.append((tag, float(lam), float(sigma)))
        g["variant"] = "hybrid"
    else:
        lam = args.lam if args.lam is not None else g["lambda_geo"]
        sigma = args.sigma_d if args.sigma_d is not None else g["sigma_d"]
        custom = args.lam is not None or args.sigma_d is not None
        tag = args.tag or (grid_tag(float(lam), float(sigma)) if custom else g["variant"])
        jobs = [(tag, lam, sigma)]

    train_series = None
    if g["variant"] != "geo":
        lo, hi = split.bounds("train")
        # Original values of the train partition only; no imputation, no val/test.
        wide = to_wide(bundle.pm25, ids, index)
        train_series = wide.to_numpy(dtype=np.float64)[lo:hi]

    for tag, lam, sigma in jobs:
        g["lambda_geo"], g["sigma_d"] = lam, sigma
        adj, meta = build_adjacency(lat, lon, train_series, cfg)
        path = save_adjacency(adj, {**meta, "station_ids": ids}, tag)
        print(
            f"{tag:<18} lambda {meta['lambda_geo']:.2f}  sigma_d {meta['sigma_d_km']:6.1f} km  "
            f"edges {meta['n_edges']:>6,}  degree {meta['mean_degree']:.2f}  "
            f"longest edge {meta['max_edge_length_km']:.0f} km  "
            f"isolated {meta['n_isolated_nodes']}"
        )
    print(f"\nSaved to {path.parent}")
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    from . import preprocess as pp

    cfg = _load(args)
    bundle = load_bundle(cfg)
    index = hourly_index(cfg)
    split = build_split(cfg, index)

    print("Preprocessing; parameters come from the train partition only\n")
    prepared = pp.prepare(bundle, index, split)

    p = prepared.params
    n_time, n_station, n_phys = prepared.values.shape
    print(f"Feature matrix  : {n_time:,} hours x {n_station:,} stations x {n_phys} features")
    print(f"Physical        : {', '.join(p.feature_order)}")
    print(f"Temporal        : {', '.join(pp.TEMPORAL_FEATURES)}")
    print(f"Input channels  : {prepared.n_input_features} (physical + time + mask)")

    observed = prepared.mask.mean(axis=(0, 1))
    print("\nShare of original observations per feature:")
    for name, frac in zip(p.feature_order, observed):
        print(f"  {name:<12} {frac:6.2%}")

    valid = prepared.target_mask.mean()
    print(f"\nValid PM2.5 targets: {valid:.2%} (targets are never imputed)")
    print(f"PM2.5 normalisation: mean {p.pm25_mean:.3f}, std {p.pm25_std:.3f} ug/m3")

    win = cfg["window"]
    print()
    for subset in ("train", "val", "test"):
        starts = pp.subset_starts(split, subset, cfg)
        gb = pp.sample_bytes(prepared, cfg, len(starts)) / 1024**3
        print(f"Samples {subset:<5}     : {len(starts):>6,}  ({gb:.1f} GB if assembled at once)")

    out = pp.save(prepared)
    print(f"\nSaved to {out.relative_to(project_root())}")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from .train import resolve_run_dir, status

    names = args.names or [args.name]
    for i, n in enumerate(names):
        if i:
            print("\n" + "-" * 60)
        print(status(n, resolve_run_dir(n, args.checkpoint_dir)))
    return 0


_TEST_GUARD = (
    "The test set is only touched after every modelling decision is frozen.\n"
    "If that stage has been reached, repeat with --allow-test."
)


_HOLDOUT_GUARD = (
    "The hold-out period is evaluated once, after all of its validation\n"
    "gates have passed (`stgt holdout-build`).\n"
    "If that stage has been reached, repeat with --allow-holdout."
)


def _load_holdout(cfg: dict, results_dir: str | None):
    """Hold-out tensors, their Split and the results folder (default artifacts/holdout/results)."""
    from . import holdout as ho

    prepared, split = ho.load(cfg)
    root = results_dir or str(ho.holdout_dir(cfg) / "results")
    return prepared, split, root


def cmd_holdout_build(args: argparse.Namespace) -> int:
    """Build the hold-out data and run validation gates 1-3."""
    from . import holdout as ho

    cfg = _load(args)
    ok = True

    print("Gate 1: PM2.5 Jul-Sep 2025 rebuilt vs original bundle")
    g1 = ho.check_pm25_matches_bundle(cfg, "2025-07-01 00:00", "2025-09-30 23:00")
    print(f"  rows {g1['rows_rebuilt']:,} vs {g1['rows_bundle']:,}, same keys "
          f"{g1['same_keys']}, max diff {g1['max_abs_diff']}  -> "
          f"{'PASS' if g1['passed'] else 'FAIL'}")
    ok &= g1["passed"]

    print("\nGate 2: ERA5 2025-09 re-extracted vs existing table")
    g2 = ho.check_era5_matches_existing(cfg, "2025-09")
    print(f"  rows {g2['rows_new']:,} vs {g2['rows_existing']:,}, same keys "
          f"{g2['same_keys']}, max diff {g2['max_abs_diff']}  -> "
          f"{'PASS' if g2['passed'] else 'FAIL'}")
    ok &= g2["passed"]

    out = ho.holdout_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gates.json").write_text(json.dumps({"gate1_pm25": g1, "gate2_era5": g2},
                                               indent=2, default=str), encoding="utf-8")
    if not ok:
        print("\nA gate failed; the hold-out data were NOT built.", file=sys.stderr)
        return 1
    if args.check_only:
        return 0

    index = ho.holdout_index(cfg)
    print(f"\nHold-out period: {index[0]} .. {index[-1]} ({len(index):,} hours)")
    pm25 = ho.build_pm25(cfg, index[0], index[-1])
    pm25.to_parquet(out / "pm25_hourly.parquet", index=False)
    print(f"  PM2.5 {len(pm25):,} rows")
    era5 = ho.extract_era5(cfg, ho.months_between(index))
    era5.to_parquet(out / "era5_station_hourly.parquet", index=False)

    print("\nGate 3: preprocessing with frozen parameters")
    prepared = ho.prepare(cfg, pm25, era5, index)
    path = ho.save(cfg, prepared, index)
    print("  station, country and feature order match params.json  -> PASS")

    valid = prepared.target_mask.mean()
    print(f"\nValid hourly PM2.5 targets: {valid:.2%}")
    countries = np.asarray(prepared.params.countries)
    for c in sorted(set(countries)):
        print(f"  {c:<12} {prepared.target_mask[:, countries == c].mean():.2%}")
    era5_nan = np.isnan(prepared.values).sum()
    print(f"NaN in the feature tensor after imputation: {era5_nan}")
    print(f"\nSaved to {path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from . import preprocess as pp
    from .evaluate import MODELS, evaluate_run
    from .train import resolve_run_dir

    if args.subset == "test" and not args.allow_test:
        print(_TEST_GUARD, file=sys.stderr)
        return 1
    if args.subset == "holdout" and not args.allow_holdout:
        print(_HOLDOUT_GUARD, file=sys.stderr)
        return 1

    cfg = _load(args)
    if args.subset == "holdout":
        try:
            prepared, split, args.results_dir = _load_holdout(cfg, args.results_dir)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        index = hourly_index(cfg)
        split = build_split(cfg, index)
        try:
            prepared = pp.load()
        except FileNotFoundError:
            print("No preprocessed data. Run `stgt preprocess`.", file=sys.stderr)
            return 1

    if args.run:
        run = resolve_run_dir(args.run, args.checkpoint_dir)
        if not (run / "best.pt").exists():
            print(f"{run / 'best.pt'} not found; the run has not finished an epoch.",
                  file=sys.stderr)
            return 1
        report = evaluate_run(
            run, prepared, split, args.subset, device=args.device,
            batch_size=args.batch_size, root=args.results_dir,
        )
    else:
        report = MODELS[args.model](prepared, split, args.subset, cfg, root=args.results_dir)

    print(f"Model   : {report.model}")
    print(f"Subset  : {report.subset}")
    print(f"Unit    : ug/m3 (predictions converted back to the original unit)\n")
    print(report.to_table())
    x = report.extra
    print("\nPer country (Macro-MAE):")
    for c, v in x["per_country"].items():
        print(f"  {c:<12} {v['macro_mae']:7.3f}   ({v['n_stations']} stations)")
    hp = x["high_pm"]
    print(f"High PM2.5 (>= {hp['threshold_ug_m3']:.1f} ug/m3): Macro-MAE "
          f"{hp['macro_mae']:.3f} on {hp['n_targets']:,} targets")
    print(
        f"\nSamples : {report.n_samples:,}"
        f"\nTargets evaluated: {report.n_targets_evaluated:,} of "
        f"{report.n_targets_total:,} "
        f"({report.n_targets_evaluated / report.n_targets_total:.2%})"
    )
    from .evaluate import results_dir
    print(f"\nSaved to {results_dir(args.results_dir)}")
    return 0


def cmd_show_graph(args: argparse.Namespace) -> int:
    from . import graph_view as gv

    cfg = _load(args)
    bundle = load_bundle(cfg, require_era5=False)
    try:
        adj, meta = gv.load_adjacency(args.variant)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.station is not None:
        print(f"Neighbours of station {args.station} in graph {meta['variant']}\n")
        print(gv.neighbours(adj, meta, bundle.stations, args.station).to_string(index=False))
        return 0

    print(gv.summarize(adj, meta, bundle.stations))
    if args.plot:
        path = gv.plot(adj, meta, bundle.stations, out=args.out, lang=args.lang)
        print(f"\nGraph map saved to {path}")
    return 0


def cmd_show_era5(args: argparse.Namespace) -> int:
    from . import era5_view as ev

    cfg = _load(args)
    bundle = load_bundle(cfg, require_era5=False)
    try:
        era5 = ev.load_station_table(cfg)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    if args.station is not None:
        print(ev.verify_against_grid(cfg, bundle.stations, era5, args.station, args.var))
        print(f"\nFirst {args.hours} hours of station {args.station}:\n")
        print(ev.station_series(era5, args.station, args.hours).to_string(index=False))
        return 0

    print(ev.summarize(era5, bundle.stations))
    if args.plot:
        path = ev.plot(cfg, bundle.stations, era5, country=args.country, var=args.var)
        print(f"\nVerification map saved to {path.relative_to(project_root())}")
    return 0


def default_graph_tag(arch: str, variant: str) -> str | None:
    """Graph used when --graph is not given.

    Model ablation variants (noedgebias, notemporal) and the graph baselines
    use the main hybrid graph; the geo and pm variants use their own graph.
    """
    if arch == "gru" or (arch == "stgt" and variant == "nograph"):
        return None
    if arch == "stgt" and variant in ("geo", "pm"):
        return variant
    return "hybrid"


def cmd_train(args: argparse.Namespace) -> int:
    from . import preprocess as pp
    from .graph_view import load_adjacency
    from .train import train

    cfg = _load(args)
    if args.variant:
        cfg["graph"]["variant"] = args.variant
    cfg["model"]["arch"] = args.model
    cfg.setdefault("features", {})["set"] = args.features
    index = hourly_index(cfg)
    split = build_split(cfg, index)

    try:
        prepared = pp.load()
    except FileNotFoundError:
        print("No preprocessed data. Run `stgt preprocess`.", file=sys.stderr)
        return 1

    tag = args.graph or default_graph_tag(args.model, cfg["graph"]["variant"])
    adjacency = None
    if tag is not None:
        try:
            adjacency, meta = load_adjacency(tag)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        cfg["graph"]["tag"] = tag
        # Stored in the run's config.json so evaluation can verify that the
        # graph on disk is still the one used in training.
        cfg["graph"]["built"] = {
            k: meta[k] for k in ("lambda_geo", "sigma_d_km", "max_edge_km", "n_edges") if k in meta
        }

    state = train(
        prepared, split, cfg, adjacency,
        name=args.name, seed=args.seed,
        max_epochs=args.max_epochs, max_minutes=args.max_minutes,
        save_every_steps=args.save_every, val_limit=args.val_limit,
        train_limit=args.train_limit, batch_size=args.batch_size,
        grad_accum=args.grad_accum, device=args.device,
        resume=not args.restart, checkpoint_dir=args.checkpoint_dir,
        precision=args.precision,
    )
    # Exit code 3: stopped by the time budget; the run is unfinished and must be
    # resumed. `stgt queue` uses it to tell such runs from finished ones.
    max_epochs = args.max_epochs if args.max_epochs is not None else cfg["train"]["max_epochs"]
    return 0 if state.finished or state.epoch >= max_epochs else 3


def cmd_queue(args: argparse.Namespace) -> int:
    from .queue import parse_plan, run_queue, shard_jobs

    variables = {}
    for item in args.var:
        key, sep, value = item.partition("=")
        if not sep:
            print(f"--var must have the form NAME=value, got {item!r}", file=sys.stderr)
            return 1
        variables[key] = value
    try:
        jobs = parse_plan(Path(args.plan).read_text(encoding="utf-8"), variables)
    except ValueError as exc:
        print(f"{args.plan}: {exc}", file=sys.stderr)
        return 1
    if args.only:
        jobs = [j for j in jobs if j.name in set(args.only)]
    if args.shard:
        try:
            jobs = shard_jobs(jobs, args.shard)
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 1
    print(f"{len(jobs)} runs from {args.plan}, {args.slots} in parallel, "
          f"budget {args.hours} h, precision {args.precision}\n")
    if args.dry_run:
        for j in jobs:
            print(f"  {j.name:<28} {shlex.join([*j.global_args, 'train', *j.args])}")
        return 0

    extra = []
    if args.grad_accum != 1:
        extra += ["--grad-accum", str(args.grad_accum)]
    if args.val_limit:
        extra += ["--val-limit", str(args.val_limit)]
    outcome = run_queue(
        jobs, args.slots, args.hours, args.device, args.precision,
        Path(args.checkpoint_dir), Path(args.results_dir), Path(args.logs_dir),
        train_extra=extra, evaluate=not args.no_evaluate,
    )
    return 0 if all(v.startswith("finished") for v in outcome.values()) else 3


def cmd_summarize(args: argparse.Namespace) -> int:
    from .evaluate import results_dir, summarize_runs

    if args.subset == "test" and not args.allow_test:
        print(_TEST_GUARD, file=sys.stderr)
        return 1
    if args.subset == "holdout" and not args.results_dir:
        from . import holdout as ho
        args.results_dir = str(ho.holdout_dir(_load(args)) / "results")
    try:
        s = summarize_runs(args.runs, args.subset, args.results_dir)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f"{s['n_runs']} runs on {s['subset']}: {', '.join(s['runs'])}\n")
    print(f"{'horizon':>9} {'MAE':>17} {'RMSE':>17}")
    for i, h in enumerate(s["horizons_hours"]):
        print(f"{h:>7} h {s['mae']['mean'][i]:8.3f} ± {s['mae']['std'][i]:6.3f} "
              f"{s['rmse']['mean'][i]:8.3f} ± {s['rmse']['std'][i]:6.3f}")
    print(f"{'Macro-MAE':>9} {s['macro_mae']['mean']:8.3f} ± {s['macro_mae']['std']:6.3f}")
    print(f"{'High PM':>9} {s['high_pm_macro_mae']['mean']:8.3f} ± "
          f"{s['high_pm_macro_mae']['std']:6.3f}")
    for c, v in s["per_country_macro_mae"].items():
        print(f"  {c:<12} Macro-MAE {v['mean']:7.3f} ± {v['std']:.3f}")
    if args.label:
        path = results_dir(args.results_dir) / f"summary_{args.label}_{args.subset}.json"
        path.write_text(json.dumps(s, indent=2), encoding="utf-8")
        print(f"\nSaved to {path}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    from . import preprocess as pp
    from .evaluate import compare, results_dir

    if args.subset == "test" and not args.allow_test:
        print(_TEST_GUARD, file=sys.stderr)
        return 1
    cfg = _load(args)
    if args.subset == "holdout":
        try:
            prepared, split, args.results_dir = _load_holdout(cfg, args.results_dir)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
    else:
        split = build_split(cfg, hourly_index(cfg))
        prepared = pp.load()
    b = cfg["evaluate"]["bootstrap"]
    try:
        r = compare(
            args.a, args.b, args.subset, prepared, split, cfg,
            block_hours=b["block_hours"], n_resamples=b["n_resamples"],
            confidence=b["confidence"], root=args.results_dir,
        )
    except FileNotFoundError as exc:
        print(f"{exc}\nRun `stgt evaluate` for both models first.", file=sys.stderr)
        return 1
    print(f"Macro-MAE({r['a']}) - Macro-MAE({r['b']}) on {r['subset']}, "
          f"intersection of valid targets ({r['n_targets']:,} targets)\n")
    print(f"  difference   {r['macro_mae_diff']:+.4f} ug/m3")
    print(f"  CI {r['confidence']:.0%}       [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]  "
          f"(blocks of {r['block_hours']} h, {r['n_resamples']} resamples)")
    print(f"  per horizon  {', '.join(f'{v:+.3f}' for v in r['mae_diff_per_horizon'])}")
    verdict = ("A better" if r["ci_high"] < 0 else "A worse") if r["significant"] \
        else "not significant"
    print(f"  verdict      {verdict}")
    path = results_dir(args.results_dir) / f"compare_{r['a']}_vs_{r['b']}_{r['subset']}.json"
    path.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\nSaved to {path}")
    return 0


def cmd_plot_runs(args: argparse.Namespace) -> int:
    from .run_view import plot_phase

    for fase in args.fase:
        for metric in args.metric:
            for path in plot_phase(fase, args.checkpoint_dir, args.out_dir, metric, args.lang):
                print(f"Saved to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stgt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML configuration file")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="SECTION.KEY=VALUE",
                        help="override one configuration value; may be repeated")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-data", help="inspect the dataset bundle")
    p_era5 = sub.add_parser("extract-era5", help="bilinear extraction of ERA5 to stations")
    p_era5.add_argument(
        "--overwrite", action="store_true", help="overwrite an existing ERA5 table"
    )
    sub.add_parser("split", help="show the chronological split")
    p_graph = sub.add_parser("build-graph", help="build adjacency matrices")
    p_graph.add_argument(
        "--variant", choices=["hybrid", "geo", "pm"], help="graph ablation variant"
    )
    p_graph.add_argument("--lambda", dest="lam", type=float, default=None,
                         help="override lambda_geo from the configuration")
    p_graph.add_argument("--sigma-d", type=float, default=None, help="override sigma_d (km)")
    p_graph.add_argument("--tag", default=None, help="graph file name; default is the variant name")
    p_graph.add_argument("--grid", action="store_true",
                         help="build the whole graph.grid (lambda x sigma_d)")
    p_show = sub.add_parser("show-graph", help="inspect a built graph")
    p_show.add_argument("--tag", "--variant", dest="variant", default="hybrid",
                        help="graph name, e.g. hybrid, geo, grid_l025_s150")
    p_show.add_argument("--plot", action="store_true", help="save the graph map as PNG")
    p_show.add_argument("--out", type=Path, default=None, help="PNG path; default artifacts/graph")
    p_show.add_argument("--lang", default="en", choices=["id", "en"], help="language of the map text")
    p_show.add_argument(
        "--station", type=int, help="show the neighbours of one station only"
    )
    p_e5 = sub.add_parser("show-era5", help="inspect the bilinear ERA5 extraction")
    p_e5.add_argument("--plot", action="store_true", help="save a verification map PNG")
    p_e5.add_argument("--station", type=int, help="verify one station against the grid")
    p_e5.add_argument("--var", default="t2m", choices=list(ERA5_VARS))
    p_e5.add_argument("--country", default="Thailand")
    p_e5.add_argument("--hours", type=int, default=12)
    sub.add_parser("preprocess", help="imputation, normalisation and temporal features")
    p_tr = sub.add_parser("train", help="train STGT or a baseline with checkpoint-resume")
    p_tr.add_argument("--name", default="stgt", help="run name, used as the checkpoint folder")
    p_tr.add_argument("--model", default="stgt", choices=list(ARCHITECTURES),
                      help="architecture: stgt or baseline gru/stgcn/gcngru (gcngru = T-GCN)")
    p_tr.add_argument("--variant",
                      choices=["hybrid", "geo", "pm", "nograph", "noedgebias", "notemporal"],
                      help="STGT graph ablation variant")
    p_tr.add_argument("--graph", default=None,
                      help="graph tag, e.g. grid_l025_s150; default follows the variant")
    p_tr.add_argument("--features", default="full", choices=list(FEATURE_SETS),
                      help="feature-ablation set")
    p_tr.add_argument("--checkpoint-dir", default=None,
                      help="parent checkpoint folder, e.g. on Google Drive")
    p_tr.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"],
                      help="must be the same for every run being compared")
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--max-epochs", type=int, default=None)
    p_tr.add_argument("--max-minutes", type=float, default=None,
                      help="stop cleanly once this time budget is used up")
    p_tr.add_argument("--save-every", type=int, default=50, help="checkpoint every N steps")
    p_tr.add_argument("--val-limit", type=int, default=None, help="limit validation samples")
    p_tr.add_argument("--train-limit", type=int, default=None, help="limit train samples")
    p_tr.add_argument("--batch-size", type=int, default=None,
                      help="EFFECTIVE batch size; default from configs/default.yaml")
    p_tr.add_argument("--grad-accum", type=int, default=1,
                      help="split the effective batch into N micro-batches when VRAM is short")
    p_tr.add_argument("--device", default="cpu", help="cpu or cuda")
    p_tr.add_argument("--restart", action="store_true", help="ignore checkpoints and start over")

    p_st = sub.add_parser("status", help="training progress")
    p_st.add_argument("--name", default="stgt", help="run name")
    p_st.add_argument("names", nargs="*", help="several run names at once")
    p_st.add_argument("--checkpoint-dir", default=None)

    p_eval = sub.add_parser("evaluate", help="MAE, RMSE and Macro-MAE per horizon")
    p_eval.add_argument("--model", default="persistence", choices=["persistence"],
                        help="baseline without training")
    p_eval.add_argument("--run", default=None, help="trained run name (uses best.pt)")
    p_eval.add_argument("--subset", default="val", choices=["train", "val", "test", "holdout"])
    p_eval.add_argument("--checkpoint-dir", default=None)
    p_eval.add_argument("--results-dir", default=None)
    p_eval.add_argument("--device", default="cpu")
    p_eval.add_argument("--batch-size", type=int, default=8)
    p_eval.add_argument(
        "--allow-test",
        action="store_true",
        help="allow evaluation on the test set once modelling decisions are frozen",
    )
    p_eval.add_argument(
        "--allow-holdout",
        action="store_true",
        help="allow evaluation on the hold-out period once its gates have passed",
    )

    p_hb = sub.add_parser("holdout-build",
                          help="build the hold-out period data and run the validation gates")
    p_hb.add_argument("--check-only", action="store_true",
                      help="run gates 1-2 only, without building the hold-out data")

    p_q = sub.add_parser("queue", help="run several runs in parallel from a plan file")
    p_q.add_argument("plan", help="plan file, e.g. configs/plans/phase1_grid.txt")
    p_q.add_argument("--slots", type=int, default=3, help="number of parallel runs on this GPU")
    p_q.add_argument("--hours", type=float, default=23.0, help="session time budget")
    p_q.add_argument("--device", default="cuda")
    p_q.add_argument("--precision", default="fp32", choices=["fp32", "tf32", "bf16"])
    p_q.add_argument("--checkpoint-dir", required=True)
    p_q.add_argument("--results-dir", required=True)
    p_q.add_argument("--logs-dir", required=True)
    p_q.add_argument("--var", action="append", default=[], metavar="NAME=value",
                     help="fill {NAME} in the plan, e.g. GRAPH=grid_l025_s150")
    p_q.add_argument("--grad-accum", type=int, default=1)
    p_q.add_argument("--val-limit", type=int, default=None,
                     help="validation subsample for early stopping (same for every run)")
    p_q.add_argument("--only", nargs="+", default=None, help="run only some of the runs")
    p_q.add_argument("--shard", default=None, metavar="I/K",
                     help="runtime I of K: take runs I, I+K, I+2K, ...")
    p_q.add_argument("--no-evaluate", action="store_true")
    p_q.add_argument("--dry-run", action="store_true", help="show the plan without running it")

    p_sum = sub.add_parser("summarize", help="mean and standard deviation across seeds")
    p_sum.add_argument("runs", nargs="+", help="names of evaluated runs")
    p_sum.add_argument("--subset", default="val", choices=["val", "test", "holdout"])
    p_sum.add_argument("--label", default=None, help="save the summary under this name")
    p_sum.add_argument("--results-dir", default=None)
    p_sum.add_argument("--allow-test", action="store_true")

    p_cmp = sub.add_parser("compare", help="paired block bootstrap of two models")
    p_cmp.add_argument("--a", required=True, help="model under test, e.g. stgt_hybrid_s0")
    p_cmp.add_argument("--b", required=True, help="reference model, e.g. persistence")
    p_cmp.add_argument("--subset", default="val", choices=["val", "test", "holdout"])
    p_cmp.add_argument("--results-dir", default=None)
    p_cmp.add_argument("--allow-test", action="store_true")

    p_plot = sub.add_parser("plot-runs", help="val Macro-MAE and train loss curves, one diagram per variable")
    p_plot.add_argument("--fase", nargs="+", default=["1", "2", "3"], choices=["1", "2", "3"])
    p_plot.add_argument("--metric", nargs="+", default=["val", "loss"], choices=["val", "loss"])
    p_plot.add_argument("--checkpoint-dir", required=True, help="folder containing one subfolder per run")
    p_plot.add_argument("--out-dir", default=None, help="default artifacts/figures")
    p_plot.add_argument("--lang", default="en", choices=["id", "en"], help="language of the diagram text")

    args = parser.parse_args(argv)
    handlers = {
        "check-data": cmd_check_data,
        "extract-era5": cmd_extract_era5,
        "split": cmd_split,
        "build-graph": cmd_build_graph,
        "show-graph": cmd_show_graph,
        "show-era5": cmd_show_era5,
        "plot-runs": cmd_plot_runs,
        "preprocess": cmd_preprocess,
        "train": cmd_train,
        "status": cmd_status,
        "evaluate": cmd_evaluate,
        "holdout-build": cmd_holdout_build,
        "summarize": cmd_summarize,
        "compare": cmd_compare,
        "queue": cmd_queue,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
