"""Preprocessing.

Steps, in order:

1. merge PM2.5 and meteorology into a time x station matrix
2. missingness mask, then per-station median imputation
3. z-score standardisation
4. cyclic temporal features
5. multi-horizon sliding-window samples

All parameters (medians and z-score statistics) are computed from the train
partition only and applied unchanged to validation and test.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import project_root
from .data import Bundle, to_wide
from .era5 import ERA5_VARS
from .split import Split, window_starts

# Physical features that are imputed and normalised. Their order is fixed here
# and saved with the parameters so columns are never swapped between steps.
PHYSICAL_FEATURES = ("pm25", *ERA5_VARS, "wind_speed")

# Cyclic time features. Identical for every station, so they are stored
# separately and broadcast when samples are assembled.
TEMPORAL_FEATURES = (
    "hour_sin", "hour_cos",
    "dow_sin", "dow_cos",
    "doy_sin", "doy_cos",
)

# Name in the features.temporal_cyclic setting -> TEMPORAL_FEATURES columns.
TEMPORAL_GROUPS = {
    "hour_of_day": ("hour_sin", "hour_cos"),
    "day_of_week": ("dow_sin", "dow_cos"),
    "day_of_year": ("doy_sin", "doy_cos"),
}


def temporal_indices(names: list[str] | None = None) -> list[int]:
    """Temporal feature columns in use, according to ``features.temporal_cyclic``.

    Without an argument every temporal feature is used. Day of year can be
    dropped because in a 12-month period each date occurs only once, so the
    dates in validation and test are never seen during training.
    """
    names = list(TEMPORAL_GROUPS) if names is None else list(names)
    unknown = [n for n in names if n not in TEMPORAL_GROUPS]
    if unknown:
        raise ValueError(
            f"Unknown temporal features {unknown}; choose from {list(TEMPORAL_GROUPS)}"
        )
    keep = {c for n in names for c in TEMPORAL_GROUPS[n]}
    return [i for i, c in enumerate(TEMPORAL_FEATURES) if c in keep]


# Physical feature groups removed in the feature ablation. PM2.5 and the
# temporal features are always kept. Missing-mask channels follow their feature.
FEATURE_GROUPS = {
    "wind": ("u10", "v10", "wind_speed"),
    "thermo": ("t2m", "d2m", "sp", "blh"),
    "precip": ("tp",),
}
FEATURE_SETS = {
    "full": (),
    "pm_only": ("wind", "thermo", "precip"),
    "no_wind": ("wind",),
    "no_thermo": ("thermo",),
    "no_precip": ("precip",),
}


def feature_indices(feature_order: list[str], feature_set: str = "full") -> list[int]:
    """Indices of the physical features used by one feature-ablation variant.

    Selection happens when samples are assembled, not during preprocessing, so
    imputation medians and z-score statistics are identical across variants
    and performance differences do not come from preprocessing.
    """
    if feature_set not in FEATURE_SETS:
        raise ValueError(
            f"Unknown feature set {feature_set!r}; choose from {sorted(FEATURE_SETS)}"
        )
    dropped = {f for group in FEATURE_SETS[feature_set] for f in FEATURE_GROUPS[group]}
    return [i for i, name in enumerate(feature_order) if name not in dropped]


@dataclass
class PreprocessParams:
    """Parameters frozen from the train partition and reused.

    Saved to disk so later experiments, including the ablations, use exactly
    the same values without recomputing them.
    """

    feature_order: list[str]
    station_ids: list[int]
    countries: list[str]
    station_median: np.ndarray            # (n_stations, n_features)
    country_median: dict[str, np.ndarray]  # fallback when a station median is missing
    mean: np.ndarray                      # (n_features,)
    std: np.ndarray

    @property
    def pm25_mean(self) -> float:
        """Used to convert predictions back to the original unit."""
        return float(self.mean[self.feature_order.index("pm25")])

    @property
    def pm25_std(self) -> float:
        return float(self.std[self.feature_order.index("pm25")])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            station_median=self.station_median,
            mean=self.mean,
            std=self.std,
            country_names=np.array(list(self.country_median), dtype=object),
            country_values=np.stack(list(self.country_median.values())),
        )
        path.with_suffix(".json").write_text(
            json.dumps(
                {
                    "feature_order": self.feature_order,
                    "station_ids": self.station_ids,
                    "countries": self.countries,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> "PreprocessParams":
        z = np.load(path, allow_pickle=True)
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        countries = {
            str(name): values
            for name, values in zip(z["country_names"], z["country_values"])
        }
        return cls(
            feature_order=meta["feature_order"],
            station_ids=meta["station_ids"],
            countries=meta["countries"],
            station_median=z["station_median"],
            country_median=countries,
            mean=z["mean"],
            std=z["std"],
        )


@dataclass
class Prepared:
    """Output of the preprocessing stage."""

    values: np.ndarray        # (T, N, F) normalised and imputed
    mask: np.ndarray          # (T, N, F) 1 = original observation, 0 = imputed
    temporal: np.ndarray      # (T, 6) cyclic features
    target: np.ndarray        # (T, N) PM2.5 in original units, NaN when missing
    target_mask: np.ndarray   # (T, N) True when the target is an observation
    params: PreprocessParams
    # Frozen high-PM2.5 threshold. Set for the hold-out data, which have no
    # train partition of their own; None means it is computed from train.
    fixed_high_pm: float | None = None

    @property
    def n_input_features(self) -> int:
        """Number of channels the model receives after samples are assembled."""
        return self.values.shape[2] + self.temporal.shape[1] + self.mask.shape[2]


# --------------------------------------------------------------------------
# cyclic temporal features
# --------------------------------------------------------------------------

def cyclic_encode(values: np.ndarray, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Sine-cosine encoding of a cyclic temporal feature."""
    angle = 2.0 * np.pi * values / period
    return np.sin(angle), np.cos(angle)


def temporal_features(index: pd.DatetimeIndex) -> np.ndarray:
    """(n_hours, 6) matrix: sin/cos of hour of day, day of week and day of year."""
    parts: list[np.ndarray] = []
    for values, period in (
        (index.hour.to_numpy(), 24),
        (index.dayofweek.to_numpy(), 7),
        (index.dayofyear.to_numpy(), 366),
    ):
        s, c = cyclic_encode(values.astype(np.float64), period)
        parts.extend([s, c])
    return np.stack(parts, axis=1).astype(np.float32)


def wind_speed(u10: np.ndarray, v10: np.ndarray) -> np.ndarray:
    """Wind speed derived from the u and v components."""
    return np.sqrt(u10**2 + v10**2)


def missingness_mask(x: np.ndarray) -> np.ndarray:
    """1 for an original observation, 0 for a value that will be imputed."""
    return (~np.isnan(x)).astype(np.uint8)


# --------------------------------------------------------------------------
# merging PM2.5 and meteorology
# --------------------------------------------------------------------------

def build_raw_matrix(
    bundle: Bundle, index: pd.DatetimeIndex
) -> tuple[np.ndarray, list[str]]:
    """Build a (T, N, F) array of original values; hours without data stay NaN.

    ERA5 has already been matched to the stations by ``stgt extract-era5``, so
    here both sources are only arranged into one hourly per-station structure.
    """
    if bundle.era5 is None:
        raise ValueError(
            "Per-station ERA5 table not found. Run `stgt extract-era5` first."
        )
    ids = bundle.station_ids
    n_time, n_station = len(index), len(ids)

    pm25 = to_wide(bundle.pm25, ids, index).to_numpy(dtype=np.float32)

    full = pd.MultiIndex.from_product(
        [index, ids], names=["timestamp_utc", "location_id"]
    )
    era5 = (
        bundle.era5.set_index(["timestamp_utc", "location_id"])
        .reindex(full)
        .loc[:, list(ERA5_VARS)]
        .to_numpy(dtype=np.float32)
        .reshape(n_time, n_station, len(ERA5_VARS))
    )

    u10 = era5[:, :, ERA5_VARS.index("u10")]
    v10 = era5[:, :, ERA5_VARS.index("v10")]

    raw = np.empty((n_time, n_station, len(PHYSICAL_FEATURES)), dtype=np.float32)
    raw[:, :, 0] = pm25
    raw[:, :, 1 : 1 + len(ERA5_VARS)] = era5
    raw[:, :, -1] = wind_speed(u10, v10)
    return raw, list(PHYSICAL_FEATURES)


# --------------------------------------------------------------------------
# imputation and normalisation
# --------------------------------------------------------------------------

def fit_params(
    raw: np.ndarray,
    split: Split,
    station_ids: list[int],
    countries: list[str],
    feature_order: list[str],
) -> PreprocessParams:
    """Compute per-station medians and z-score statistics from the train partition.

    Medians and statistics use valid values only, not imputed ones, so the
    normalisation reflects the distribution of actual observations. The
    validation and test partitions are never touched here.
    """
    lo, hi = split.bounds("train")
    train = raw[lo:hi]

    # A station with no valid observation at all yields a NaN median. That case
    # is handled (it falls back to the country median) and is not an error.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
        station_median = np.nanmedian(train, axis=0)          # (N, F)
        # Accumulate in float64. In float32, summing ten million large values
        # such as surface pressure (about 1e5 Pa) loses enough precision to
        # shift the mean noticeably.
        mean = np.nanmean(train, axis=(0, 1), dtype=np.float64)   # (F,)
        std = np.nanstd(train, axis=(0, 1), dtype=np.float64)

    # A feature that is constant in train would make the z-score division blow up.
    std = np.where(std < 1e-8, 1.0, std)

    country_arr = np.asarray(countries)
    country_median: dict[str, np.ndarray] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        for country in sorted(set(countries)):
            sel = country_arr == country
            country_median[country] = np.nanmedian(train[:, sel, :], axis=(0, 1))

    return PreprocessParams(
        feature_order=list(feature_order),
        station_ids=list(station_ids),
        countries=list(countries),
        station_median=station_median.astype(np.float32),
        country_median={k: v.astype(np.float32) for k, v in country_median.items()},
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
    )


def apply_params(
    raw: np.ndarray, params: PreprocessParams
) -> tuple[np.ndarray, np.ndarray]:
    """Apply imputation, then normalisation, without recomputing statistics.

    The mask is built before imputation so the model can still tell original
    observations from filled values.
    """
    mask = missingness_mask(raw)

    # A missing station median (a station with no valid observation in the
    # train partition) is replaced by the country median.
    fill = params.station_median.copy()
    country_arr = np.asarray(params.countries)
    empty = np.isnan(fill)
    if empty.any():
        for country, median in params.country_median.items():
            in_country = (country_arr == country)[:, None]
            fill = np.where(
                empty & in_country, np.broadcast_to(median, fill.shape), fill
            )
    if np.isnan(fill).any():
        raise ValueError(
            "No fallback median is available for some stations; "
            "check that the train partition actually contains observations."
        )

    values = np.where(np.isnan(raw), fill[None, :, :], raw)
    values = (values - params.mean[None, None, :]) / params.std[None, None, :]
    return values.astype(np.float32), mask


# --------------------------------------------------------------------------
# multi-horizon sliding-window samples
# --------------------------------------------------------------------------

def assemble_inputs(
    prepared: Prepared, starts: np.ndarray, input_hours: int
) -> np.ndarray:
    """Assemble the feature tensor (n_samples, input_hours, n_stations, n_features).

    Time features are broadcast to every station because they depend only on
    the timestamp, not on the location.
    """
    n_station = prepared.values.shape[1]
    offsets = np.arange(-input_hours + 1, 1)
    rows = starts[:, None] + offsets[None, :]          # (n_samples, input_hours)

    values = prepared.values[rows]                     # (S, L, N, F)
    mask = prepared.mask[rows].astype(np.float32)
    temporal = prepared.temporal[rows]                 # (S, L, 6)
    temporal = np.broadcast_to(
        temporal[:, :, None, :], (*temporal.shape[:2], n_station, temporal.shape[2])
    )
    return np.concatenate([values, temporal, mask], axis=-1)


def assemble_targets(
    prepared: Prepared, starts: np.ndarray, horizons: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """PM2.5 targets in original units and their validity flags.

    Targets are never imputed. A target without a valid observation is masked
    and excluded from both the loss and the metrics.
    """
    rows = starts[:, None] + np.asarray(horizons)[None, :]   # (n_samples, H)
    target = prepared.target[rows]                           # (S, H, N)
    target_mask = prepared.target_mask[rows]
    # Reorder to (S, N, H) so the horizon axis is last, as the metrics module
    # expects.
    return target.transpose(0, 2, 1), target_mask.transpose(0, 2, 1)


def sample_bytes(prepared: Prepared, cfg: dict[str, Any], n_samples: int) -> int:
    """Estimated memory of the feature tensor for a number of samples, in bytes."""
    n_station = prepared.values.shape[1]
    return (
        n_samples
        * cfg["window"]["input_hours"]
        * n_station
        * prepared.n_input_features
        * 4
    )


def subset_starts(split: Split, subset: str, cfg: dict[str, Any]) -> np.ndarray:
    win = cfg["window"]
    return window_starts(split, subset, win["input_hours"], win["horizons"])


def subset_samples(
    prepared: Prepared,
    split: Split,
    subset: str,
    cfg: dict[str, Any],
    limit: int | None = None,
) -> dict[str, np.ndarray]:
    """Build all samples of one partition at once.

    One sample has size ``input_hours x n_stations x n_features``; with 1672
    stations the validation partition alone exceeds a reasonable memory
    budget. This function is therefore meant for inspection with a small
    ``limit``. Training assembles each batch through ``assemble_inputs``.
    """
    starts = subset_starts(split, subset, cfg)
    if limit is not None:
        starts = starts[:limit]

    need = sample_bytes(prepared, cfg, len(starts))
    if limit is None and need > 2 * 1024**3:
        raise MemoryError(
            f"Assembling {len(starts):,} {subset} samples needs about "
            f"{need / 1024**3:.1f} GB. Use `limit` or assemble per batch."
        )

    win = cfg["window"]
    x = assemble_inputs(prepared, starts, win["input_hours"])
    y, y_mask = assemble_targets(prepared, starts, win["horizons"])
    return {"starts": starts, "x": x, "y": y, "y_mask": y_mask}


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

def prepare(
    bundle: Bundle, index: pd.DatetimeIndex, split: Split
) -> Prepared:
    """Run merging, imputation, normalisation and temporal encoding."""
    raw, feature_order = build_raw_matrix(bundle, index)

    stations = bundle.stations.set_index("location_id").loc[bundle.station_ids]
    countries = stations["country"].tolist()

    params = fit_params(raw, split, bundle.station_ids, countries, feature_order)
    values, mask = apply_params(raw, params)

    pm25_raw = raw[:, :, feature_order.index("pm25")]
    return Prepared(
        values=values,
        mask=mask,
        temporal=temporal_features(index),
        target=pm25_raw.copy(),
        target_mask=~np.isnan(pm25_raw),
        params=params,
    )


def output_dir() -> Path:
    return project_root() / "artifacts" / "preprocessed"


def save(prepared: Prepared, out: Path | None = None) -> Path:
    """Save the preprocessed tensors together with their parameters."""
    out = out or output_dir()
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "values.npy", prepared.values)
    np.save(out / "mask.npy", prepared.mask)
    np.save(out / "temporal.npy", prepared.temporal)
    np.save(out / "target.npy", prepared.target)
    np.save(out / "target_mask.npy", prepared.target_mask)
    prepared.params.save(project_root() / "artifacts" / "scalers" / "params.npz")
    return out


def load(out: Path | None = None) -> Prepared:
    out = out or output_dir()
    return Prepared(
        values=np.load(out / "values.npy"),
        mask=np.load(out / "mask.npy"),
        temporal=np.load(out / "temporal.npy"),
        target=np.load(out / "target.npy"),
        target_mask=np.load(out / "target_mask.npy"),
        params=PreprocessParams.load(
            project_root() / "artifacts" / "scalers" / "params.npz"
        ),
    )
