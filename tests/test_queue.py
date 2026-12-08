"""Tests for the parallel run queue (stgt queue). Does not need torch."""

import json
import sys
import time
from pathlib import Path

import pytest

from stgt.queue import LOCK_NAME, locked_by_other, parse_plan, run_queue

ROOT = Path(__file__).resolve().parents[1]


def test_plan_parsed_with_variables_and_global_options():
    jobs = parse_plan(
        "# comment\n\nrun_a  --graph {G} --seed 0   # note\n"
        "run_b --seed 1 --set model.n_spatial_blocks=1 --config c.yaml {HP}\n",
        {"G": "grid_l050_s100", "HP": "--set model.dropout=0.2"},
    )
    assert [j.name for j in jobs] == ["run_a", "run_b"]
    assert jobs[0].args == ["--graph", "grid_l050_s100", "--seed", "0"]
    assert jobs[1].args == ["--seed", "1"]
    assert jobs[1].global_args == [
        "--set", "model.n_spatial_blocks=1", "--config", "c.yaml", "--set", "model.dropout=0.2",
    ]


def test_empty_variable_allowed():
    jobs = parse_plan("r --seed 0 {HP}", {"HP": ""})
    assert jobs[0].args == ["--seed", "0"] and jobs[0].global_args == []


@pytest.mark.parametrize("text,match", [
    ("r --graph {G}", "variable"),
    ("r --device cuda", "set by the queue"),
    ("r --seed 0\nr --seed 1", "duplicate"),
    ("--seed 0", "run name"),
])
def test_invalid_plan_rejected(text, match):
    with pytest.raises(ValueError, match=match):
        parse_plan(text, {})


def test_bundled_plan_files_valid():
    vars_ = {"GRAPH": "grid_l050_s100", "GEO": "grid_l100_s100", "HP": "", "FEAT": ""}
    total = 0
    for path in sorted((ROOT / "configs" / "plans").glob("*.txt")):
        total += len(parse_plan(path.read_text(encoding="utf-8"), vars_))
    assert total == 9 + 7 + 39 + 4 + 4  # phase 1, 2, 3, step A, step A root


def test_shards_cover_plan_without_overlap():
    from stgt.queue import shard_jobs

    jobs = parse_plan("\n".join(f"r{i} --seed 0" for i in range(10)), {})
    parts = [[j.name for j in shard_jobs(jobs, f"{i}/3")] for i in (1, 2, 3)]
    assert parts[0] == ["r0", "r3", "r6", "r9"]
    all_names = sum(parts, [])
    assert sorted(all_names) == sorted(j.name for j in jobs) and len(all_names) == len(set(all_names))
    for bad in ("0/3", "4/3", "2", "a/b"):
        with pytest.raises(ValueError, match="shard"):
            shard_jobs(jobs, bad)


FAKE = """
import sys
args = sys.argv[1:]
name = args[args.index('--name') + 1] if '--name' in args else args[args.index('--run') + 1]
if 'train' in args:
    sys.exit(3 if 'cut' in name else 1 if 'bad' in name else 0)
sys.exit(0)
"""


def test_queue_distinguishes_finished_cut_and_failed(tmp_path):
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE)
    jobs = parse_plan("ok --seed 0\ncut --seed 0\nbad --seed 0\nok2 --seed 1", {})
    out = run_queue(
        jobs, slots=2, hours=1.0, device="cpu", precision="fp32",
        checkpoint_dir=tmp_path / "ck", results_dir=tmp_path / "res", logs_dir=tmp_path / "log",
        margin_minutes=0.0, min_minutes=0.0, poll_seconds=0.05,
        command=[sys.executable, str(fake)],
    )
    assert out["ok"].startswith("finished") and out["ok2"].startswith("finished")
    assert out["cut"].startswith("cut off")
    assert out["bad"].startswith("FAILED")
    # The lock is released when done, and the log records the command.
    assert not (tmp_path / "ck" / "ok" / LOCK_NAME).exists()
    assert "--max-minutes" in (tmp_path / "log" / "ok.log").read_text()


def test_run_locked_by_other_session_skipped(tmp_path):
    lock = tmp_path / "ck" / "r" / LOCK_NAME
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps({"owner": "other-host:1", "since": time.time()}))
    assert locked_by_other(tmp_path / "ck", "r") == "other-host:1"
    out = run_queue(
        parse_plan("r --seed 0", {}), slots=1, hours=1.0, device="cpu", precision="fp32",
        checkpoint_dir=tmp_path / "ck", results_dir=tmp_path / "res", logs_dir=tmp_path / "log",
        margin_minutes=0.0, min_minutes=0.0, poll_seconds=0.01,
        command=[sys.executable, "-c", "raise SystemExit(1)"],
    )
    assert out["r"].startswith("skipped")
