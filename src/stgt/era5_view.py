"""Inspection of the bilinear ERA5 extraction.

This module only reads; nothing is recomputed here except to verify values
against the original grid.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import project_root
from .data import bundle_root, era5_station_path
from .era5 import COUNTRY_DIRS, ERA5_VARS, UNITS, BilinearWeights, _open_stream

# Human-readable names for figure titles and tables.
LABELS = {
    "t2m": "2 m temperature",
    "d2m": "2 m dewpoint temperature",
    "u10": "10 m zonal wind",
    "v10": "10 m meridional wind",
    "sp": "Surface pressure",
    "tp": "Total precipitation",
    "blh": "Boundary layer height",
}


def load_station_table(
    cfg: dict[str, Any], columns: list[str] | None = None
) -> pd.DataFrame:
    """Load the per-station ERA5 table produced by `stgt extract-era5`."""
    path = era5_station_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `stgt extract-era5` first."
        )
    return pd.read_parquet(path, columns=columns)


def summarize(era5: pd.DataFrame, stations: pd.DataFrame) -> str:
    """Summary statistics per variable with their native units."""
    lines = [
        f"Rows             : {len(era5):,}",
        f"Stations         : {era5['location_id'].nunique():,}",
        f"Unique hours     : {era5['timestamp_utc'].nunique():,}",
        f"Range            : {era5['timestamp_utc'].min()} .. {era5['timestamp_utc'].max()}",
        "",
        f"{'variable':<12} {'unit':<8} {'min':>12} {'mean':>12} {'max':>12} {'NaN':>8}",
    ]
    for var in ERA5_VARS:
        if var not in era5:
            continue
        s = era5[var]
        lines.append(
            f"{var:<12} {UNITS[var]:<8} {s.min():12.3f} {s.mean():12.3f} "
            f"{s.max():12.3f} {int(s.isna().sum()):8,}"
        )

    lines += ["", "Variables"]
    for var in ERA5_VARS:
        lines.append(f"  {var:<5} {LABELS[var]}")
    return "\n".join(lines)


def station_series(era5: pd.DataFrame, station_id: int, hours: int = 12) -> pd.DataFrame:
    """The first few hours for one station."""
    sel = era5[era5["location_id"] == station_id]
    if sel.empty:
        raise KeyError(f"Station {station_id} is not in the ERA5 table.")
    return sel.sort_values("timestamp_utc").head(hours).reset_index(drop=True)


def verify_against_grid(
    cfg: dict[str, Any],
    stations: pd.DataFrame,
    era5: pd.DataFrame,
    station_id: int,
    var: str = "t2m",
) -> str:
    """Compare a stored value with a recomputation from the original grid.

    Reopens the monthly NetCDF file in the bundle, finds the four grid points
    around the station and evaluates the bilinear formula directly. The
    result must equal the value in the parquet file.
    """
    row = stations.set_index("location_id").loc[station_id]
    country_dir = COUNTRY_DIRS[row["country"]]
    lat, lon = float(row["latitude"]), float(row["longitude"])

    sel = era5[era5["location_id"] == station_id].sort_values("timestamp_utc")
    first = sel.iloc[0]
    stamp = first["timestamp_utc"]
    month = f"{stamp.year:04d}-{stamp.month:02d}"

    zip_path = bundle_root(cfg) / cfg["dataset"]["era5_grid_dir"] / country_dir / f"{month}.zip"
    with zipfile.ZipFile(zip_path) as zf:
        member = next(
            n for n in zf.namelist()
            if n.endswith(".nc") and ("accum" if var == "tp" else "instant") in n
        )
        ds = _open_stream(io.BytesIO(zf.read(member)))

    try:
        glat = ds["lat"].values.astype(float)
        glon = ds["lon"].values.astype(float)
        grid = ds[var].transpose("time", "lat", "lon").values.astype(float)

        i = int(np.searchsorted(glat, lat) - 1)
        j = int(np.searchsorted(glon, lon) - 1)
        corners = grid[0, i : i + 2, j : j + 2]
        recomputed = BilinearWeights(glat, glon, np.array([lat]), np.array([lon])).apply(grid)[0, 0]
    finally:
        ds.close()

    stored = float(first[var])
    return "\n".join([
        f"Verification of station {station_id} ({row['country']}) at {stamp}",
        f"  station coordinates : {lat:.6f}, {lon:.6f}",
        f"  ERA5 grid cell      : lat {glat[i]:.2f}-{glat[i+1]:.2f}, "
        f"lon {glon[j]:.2f}-{glon[j+1]:.2f}",
        f"  four corners ({var}) : Q11={corners[0,0]:.4f} Q21={corners[0,1]:.4f} "
        f"Q12={corners[1,0]:.4f} Q22={corners[1,1]:.4f}",
        f"  corner range        : {corners.min():.4f} .. {corners.max():.4f}",
        "",
        f"  recomputed          : {recomputed:.6f}",
        f"  stored in parquet   : {stored:.6f}",
        f"  difference          : {abs(recomputed - stored):.2e}",
        "",
        "  The interpolated value must lie between the four corner values.",
        f"  Satisfied: {corners.min() <= recomputed <= corners.max()}",
    ])


def plot(
    cfg: dict[str, Any],
    stations: pd.DataFrame,
    era5: pd.DataFrame,
    country: str = "Thailand",
    var: str = "t2m",
    out: Path | None = None,
) -> Path:
    """Verification map: the ERA5 grid field with station points on top.

    If the interpolation is correct, station colours blend smoothly into the
    grid background instead of standing out as distinct spots.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = stations[stations["country"] == country]
    if sub.empty:
        raise KeyError(f"No stations for country {country!r}")

    stamp = era5["timestamp_utc"].min()
    month = f"{stamp.year:04d}-{stamp.month:02d}"
    zip_path = (
        bundle_root(cfg) / cfg["dataset"]["era5_grid_dir"]
        / COUNTRY_DIRS[country] / f"{month}.zip"
    )
    with zipfile.ZipFile(zip_path) as zf:
        member = next(
            n for n in zf.namelist()
            if n.endswith(".nc") and ("accum" if var == "tp" else "instant") in n
        )
        ds = _open_stream(io.BytesIO(zf.read(member)))
    try:
        glat, glon = ds["lat"].values, ds["lon"].values
        field = ds[var].transpose("time", "lat", "lon").values[0]
    finally:
        ds.close()

    at = era5[era5["timestamp_utc"] == stamp].set_index("location_id")
    ids = [i for i in sub["location_id"] if i in at.index]
    value = at.loc[ids, var].to_numpy()
    s = sub.set_index("location_id").loc[ids]

    vmin, vmax = float(field.min()), float(field.max())
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))

    for ax, judul in zip(axes, ("ERA5 0.25 degree grid", "Grid + values interpolated to stations")):
        mesh = ax.pcolormesh(glon, glat, field, cmap="viridis", vmin=vmin, vmax=vmax, shading="auto")
        ax.set_xlabel("Longitude")
        ax.set_title(judul)
        fig.colorbar(mesh, ax=ax, label=f"{LABELS[var]} ({UNITS[var]})")
    axes[0].set_ylabel("Latitude")

    # Markers shrink where stations are dense, so the white outline does not
    # hide the fill colour that is being compared with the grid background.
    size = float(np.clip(9000.0 / len(ids), 8.0, 130.0))
    axes[1].scatter(
        s["longitude"], s["latitude"], c=value, cmap="viridis", vmin=vmin, vmax=vmax,
        s=size, edgecolors="white", linewidths=min(0.6, size / 120.0), zorder=3,
    )

    fig.suptitle(
        f"Bilinear interpolation of ERA5 to station points\n"
        f"{country}, {len(ids)} stations, {stamp}",
        fontsize=12,
    )
    fig.tight_layout()

    out = out or project_root() / "artifacts" / "era5" / f"era5_{var}_{COUNTRY_DIRS[country]}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
