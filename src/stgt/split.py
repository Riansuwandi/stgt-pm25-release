"""Chronological dataset split.

A fixed chronological 70:15:15 holdout over the hourly timestamp axis. The same
time boundaries apply to every station so the spatial layout stays consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    """Index bounds of each partition on the time axis (half-open)."""

    train: tuple[int, int]
    val: tuple[int, int]
    test: tuple[int, int]
    index: pd.DatetimeIndex
    # Additional evaluation period outside the train/val/test axis.
    # Only set on the Split of the hold-out data.
    holdout: tuple[int, int] | None = None

    def bounds(self, name: str) -> tuple[int, int]:
        if name == "holdout":
            if self.holdout is None:
                raise ValueError("This split has no holdout partition")
            return self.holdout
        return {"train": self.train, "val": self.val, "test": self.test}[name]

    def slice_index(self, name: str) -> pd.DatetimeIndex:
        lo, hi = self.bounds(name)
        return self.index[lo:hi]

    def describe(self) -> pd.DataFrame:
        rows = []
        for name in ("train", "val", "test"):
            lo, hi = self.bounds(name)
            rows.append(
                {
                    "subset": name,
                    "n_hours": hi - lo,
                    "start": self.index[lo],
                    "end": self.index[hi - 1],
                }
            )
        return pd.DataFrame(rows)


def chronological_split(index: pd.DatetimeIndex, ratios: tuple[float, float, float]) -> Split:
    """Split a sorted time axis into train/val/test."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Ratios must sum to 1.0, got {ratios}")
    n = len(index)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    return Split(
        train=(0, n_train),
        val=(n_train, n_train + n_val),
        test=(n_train + n_val, n),
        index=index,
    )


def window_starts(
    split: Split,
    subset: str,
    input_hours: int,
    horizons: list[int],
) -> np.ndarray:
    """Valid sliding-window indices for one partition.

    Two rules are applied together: a sample is assigned by the time of its
    last target, and a sample is dropped if its input-to-target span crosses a
    subset boundary. The result is a buffer of ``input_hours + max(horizons)``
    hours at every boundary.
    """
    lo, hi = split.bounds(subset)
    max_h = max(horizons)
    # t = index of the last input hour; the farthest target is at t + max_h.
    first_t = lo + input_hours - 1
    last_t = hi - max_h - 1
    if last_t < first_t:
        return np.empty(0, dtype=np.int64)
    return np.arange(first_t, last_t + 1, dtype=np.int64)


def buffer_hours(input_hours: int, horizons: list[int]) -> int:
    """Length of the buffer formed at each subset boundary."""
    return input_hours + max(horizons)


def build_split(cfg: dict[str, Any], index: pd.DatetimeIndex) -> Split:
    return chronological_split(index, tuple(cfg["split"]["ratios"]))
