import numpy as np
import pandas as pd
import pytest

from stgt.split import buffer_hours, chronological_split, window_starts

INDEX = pd.date_range("2024-10-01", periods=8760, freq="h", tz="UTC")


def test_partitions_ordered_and_disjoint():
    s = chronological_split(INDEX, (0.70, 0.15, 0.15))
    assert s.train[0] == 0
    assert s.train[1] == s.val[0]
    assert s.val[1] == s.test[0]
    assert s.test[1] == len(INDEX)


def test_ratios_must_sum_to_one():
    with pytest.raises(ValueError):
        chronological_split(INDEX, (0.7, 0.2, 0.2))


def test_window_never_crosses_subset_boundary():
    s = chronological_split(INDEX, (0.70, 0.15, 0.15))
    starts = window_starts(s, "val", input_hours=24, horizons=[1, 3, 6, 12, 24])
    lo, hi = s.bounds("val")
    # the earliest input window must not reach back into train
    assert starts[0] - 24 + 1 >= lo
    # the farthest target must not reach into test
    assert starts[-1] + 24 < hi


def test_buffer_length():
    assert buffer_hours(24, [1, 3, 6, 12, 24]) == 48
