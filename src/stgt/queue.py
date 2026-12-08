"""Queue of several training runs running in parallel on one GPU.

Intended for Colab: one runtime runs several scenarios at once, and a later
session simply runs the same plan again to continue.

A plan file holds one run per line::

    # run_name  other stgt train arguments
    stgt_hybrid_s0   --graph {GRAPH} --seed 0
    gru_s0           --model gru --seed 0
    hp_1block_s0     --graph {GRAPH} --seed 0 --set model.n_spatial_blocks=1

``{NAME}`` is replaced with the value given by ``--var NAME=value``. ``--set``
and ``--config`` may appear on a run line; both are moved in front of the
subcommand automatically. Device, precision, checkpoint folder and time
budget are set by the queue, not per line, so every run is compared under the
same conditions.

Each run is:

1. trained with ``--max-minutes`` equal to the remaining session budget, so
   everything stops cleanly before the Colab runtime is disconnected;
2. when finished (early stopping or max epochs), evaluated immediately on the
   full validation set; when cut off by the time budget, left for the next
   session, which resumes it from the checkpoint;
3. locked with a ``.queue.lock`` file in its run folder, so two Colab sessions
   reading the same plan do not train the same run.
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

# Set by the queue; must not appear on a plan line.
_RESERVED = ("--name", "--device", "--precision", "--checkpoint-dir", "--max-minutes", "--restart")
# Global stgt options that must come before the subcommand.
_GLOBAL = ("--set", "--config")

LOCK_NAME = ".queue.lock"
LOCK_STALE_SECONDS = 15 * 60


@dataclass
class Job:
    name: str
    args: list[str]
    global_args: list[str] = field(default_factory=list)
    line: int = 0


def parse_plan(text: str, variables: dict[str, str] | None = None) -> list[Job]:
    """Parse a plan file into a list of runs."""
    variables = variables or {}
    jobs: list[Job] = []
    for no, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            line = line.format_map(variables)
        except KeyError as exc:
            raise ValueError(f"line {no}: variable {exc} has no value; pass it with --var") from None
        tokens = shlex.split(line)
        name, rest = tokens[0], tokens[1:]
        if name.startswith("-"):
            raise ValueError(f"line {no}: the first token must be a run name, not {name!r}")

        args, global_args = [], []
        i = 0
        while i < len(rest):
            tok = rest[i]
            flag = tok.split("=", 1)[0]
            if flag in _RESERVED:
                raise ValueError(f"line {no}: {flag} is set by the queue; remove it from the plan")
            if flag in _GLOBAL:
                if "=" in tok and tok.startswith(flag + "="):
                    global_args.append(tok)
                    i += 1
                else:
                    global_args += rest[i : i + 2]
                    i += 2
                continue
            args.append(tok)
            i += 1
        jobs.append(Job(name, args, global_args, no))

    names = [j.name for j in jobs]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"duplicate run names in the plan: {', '.join(dup)}")
    return jobs


def shard_jobs(jobs: list[Job], spec: str) -> list[Job]:
    """Part of the plan for runtime I of K (``spec`` has the form ``"I/K"``).

    This fixed split stops two runtimes from taking the same run even when
    they start at the same time. Lock files alone are not enough, because
    writes to Google Drive may become visible to another runtime late. Runs are
    dealt round-robin (I, I+K, ...) so heavy and light runs are spread evenly.
    """
    try:
        i, k = (int(x) for x in spec.split("/"))
    except ValueError:
        raise ValueError(f"--shard must have the form I/K, e.g. 2/3; got {spec!r}") from None
    if not 1 <= i <= k:
        raise ValueError(f"--shard {spec}: I must be between 1 and K")
    return [job for n, job in enumerate(jobs) if n % k == i - 1]


# --------------------------------------------------------------------------
# locks between sessions
# --------------------------------------------------------------------------

def _lock_path(checkpoint_dir: Path, name: str) -> Path:
    return checkpoint_dir / name / LOCK_NAME


def _me() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


def locked_by_other(checkpoint_dir: Path, name: str) -> str | None:
    """Lock owner if another session is working on the run, otherwise None."""
    path = _lock_path(checkpoint_dir, name)
    if not path.exists():
        return None
    if time.time() - path.stat().st_mtime > LOCK_STALE_SECONDS:
        return None  # the owner died without removing the lock
    try:
        owner = json.loads(path.read_text(encoding="utf-8")).get("owner")
    except (OSError, ValueError):
        return "unknown"
    return None if owner == _me() else owner


def _take_lock(checkpoint_dir: Path, name: str) -> None:
    path = _lock_path(checkpoint_dir, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"owner": _me(), "since": time.time()}), encoding="utf-8")


def _heartbeat(checkpoint_dir: Path, name: str) -> None:
    path = _lock_path(checkpoint_dir, name)
    if path.exists():
        os.utime(path)


def _release(checkpoint_dir: Path, name: str) -> None:
    try:
        _lock_path(checkpoint_dir, name).unlink()
    except FileNotFoundError:
        pass


# --------------------------------------------------------------------------
# queue
# --------------------------------------------------------------------------

def _already_evaluated(name: str, checkpoint_dir: Path, results_dir: Path) -> bool:
    best = checkpoint_dir / name / "best.pt"
    res = results_dir / f"{name}_val.json"
    return best.exists() and res.exists() and res.stat().st_mtime >= best.stat().st_mtime


@dataclass
class _Running:
    job: Job
    proc: subprocess.Popen
    log: object
    phase: str
    started: float


def run_queue(
    jobs: list[Job],
    slots: int,
    hours: float,
    device: str,
    precision: str,
    checkpoint_dir: Path,
    results_dir: Path,
    logs_dir: Path,
    train_extra: list[str] | None = None,
    evaluate: bool = True,
    margin_minutes: float = 15.0,
    min_minutes: float = 20.0,
    poll_seconds: float = 30.0,
    report_minutes: float = 15.0,
    command: list[str] | None = None,
) -> dict[str, str]:
    """Run a plan with ``slots`` parallel processes. Returns the status of each run.

    ``margin_minutes`` is kept free before the session limit for writing
    checkpoints and evaluating; no new run starts when less than
    ``min_minutes`` remain. ``command`` is for testing only.
    """
    command = command or [sys.executable, "-m", "stgt.cli"]
    checkpoint_dir, results_dir, logs_dir = map(Path, (checkpoint_dir, results_dir, logs_dir))
    for d in (checkpoint_dir, results_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    deadline = time.time() + hours * 3600.0
    pending = deque(jobs)
    running: list[_Running] = []
    outcome: dict[str, str] = {}
    last_report = 0.0

    def remaining_minutes() -> float:
        return (deadline - time.time()) / 60.0 - margin_minutes

    def start(job: Job, phase: str) -> None:
        if phase == "train":
            budget = max(1, int(remaining_minutes()))
            sub = [
                "train", "--name", job.name, *job.args,
                "--device", device, "--precision", precision,
                "--checkpoint-dir", str(checkpoint_dir),
                "--max-minutes", str(budget), *(train_extra or []),
            ]
        else:
            sub = [
                "evaluate", "--run", job.name, "--subset", "val",
                "--checkpoint-dir", str(checkpoint_dir), "--results-dir", str(results_dir),
                "--device", device, "--batch-size", "16",
            ]
        log = open(logs_dir / f"{job.name}.log", "a", encoding="utf-8")
        log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} {phase}: "
                  f"{shlex.join([*job.global_args, *sub])}\n")
        log.flush()
        proc = subprocess.Popen(
            [*command, *job.global_args, *sub], stdout=log, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        running.append(_Running(job, proc, log, phase, time.time()))
        print(f"[{time.strftime('%H:%M')}] start {phase:<8} {job.name}", flush=True)

    while pending or running:
        # fill free slots
        while len(running) < slots and pending:
            if remaining_minutes() < min_minutes:
                for job in pending:
                    outcome[job.name] = "not started (session time used up)"
                pending.clear()
                break
            job = pending.popleft()
            owner = locked_by_other(checkpoint_dir, job.name)
            if owner:
                outcome[job.name] = f"skipped, in progress on {owner}"
                print(f"[{time.strftime('%H:%M')}] skip {job.name}: locked by {owner}", flush=True)
                continue
            _take_lock(checkpoint_dir, job.name)
            start(job, "train")

        time.sleep(poll_seconds)

        for r in list(running):
            rc = r.proc.poll()
            if rc is None:
                _heartbeat(checkpoint_dir, r.job.name)
                continue
            r.log.close()
            running.remove(r)
            name = r.job.name
            took = (time.time() - r.started) / 60.0
            if r.phase == "train":
                if rc == 0 and evaluate and not _already_evaluated(name, checkpoint_dir, results_dir):
                    start(r.job, "evaluate")
                    continue
                outcome[name] = {
                    0: "finished" + (", already evaluated" if evaluate else ""),
                    3: "cut off by the time budget; run the queue again to continue",
                }.get(rc, f"FAILED (code {rc}), see log")
            else:
                outcome[name] = "finished and evaluated" if rc == 0 else f"finished, evaluation FAILED (code {rc})"
            _release(checkpoint_dir, name)
            print(f"[{time.strftime('%H:%M')}] {name}: {outcome[name]} ({took:.0f} m)", flush=True)

        if time.time() - last_report >= report_minutes * 60.0 and running:
            last_report = time.time()
            print(f"[{time.strftime('%H:%M')}] running: "
                  + ", ".join(f"{r.job.name}({r.phase})" for r in running)
                  + f" | queued {len(pending)} | session left {remaining_minutes():.0f} m", flush=True)

    print("\nQueue summary:")
    for job in jobs:
        print(f"  {job.name:<28} {outcome.get(job.name, '-')}")
    return outcome
