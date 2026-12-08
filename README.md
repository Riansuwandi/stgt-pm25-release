# STGT for multi-horizon PM2.5 forecasting

Code for a Spatio-Temporal Graph Transformer (STGT) that forecasts hourly PM2.5
at 1, 3, 6, 12 and 24 hours ahead for 1,672 monitoring stations in Japan, South
Korea and Thailand (October 2024 - September 2025), together with the baseline
models, the evaluation and the result files that support the paper.

- Each station is a graph node. Node features are PM2.5, ERA5 meteorology,
  cyclic time features and a missing-value mask.
- The static hybrid graph combines a haversine distance kernel (RBF) with the
  Pearson correlation of PM2.5 on the training partition through a weight
  lambda, and is then made symmetric and pruned to k neighbours.
- The adjacency matrix is used as an attention mask and as an attention bias in
  the spatial Graph Transformer. A Temporal Transformer models the time axis and
  an MLP head produces all horizons at once.

## Repository layout

```
configs/default.yaml     base configuration
configs/plans/           run plans for `stgt queue` (phases 1-3, step A)
src/stgt/                data loading, ERA5 extraction, graph, preprocessing,
                         training, evaluation, command-line interface
src/stgt/models/         STGT and the baselines (GRU, STGCN, T-GCN)
tests/                   unit tests on small synthetic data
notebooks/               Colab notebooks: training, hold-out evaluation, figures
data/stations.csv        the 1,672 stations (OpenAQ location id, country, coordinates)
results/                 result files reported in the paper (see below)
```

## Data

The raw data are not redistributed here.

- **PM2.5**: hourly measurements from OpenAQ (https://openaq.org/).
- **Meteorology**: ERA5 hourly single levels from the Copernicus Climate Data
  Store (2 m temperature, 2 m dewpoint, 10 m u/v wind, surface pressure, total
  precipitation, boundary layer height).

The code expects a dataset bundle at `data/care_fusion_clean_2024-10_2025-09/`
(set by `dataset.bundle_dir` in `configs/default.yaml`):

```
stations.csv            one row per station: country, location_id, latitude, longitude, ...
pm25_hourly.parquet     columns country, location_id, timestamp_utc (UTC), value (µg/m³)
era5/<country>/YYYY-MM.zip   monthly ERA5 grids per country (japan, south_korea, thailand)
```

`data/stations.csv` in this repository is the station list of that bundle.
Everything derived from the bundle is written to `artifacts/`; the bundle itself
is only read.

## Installation

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                        # 143 unit tests, CPU only, a few seconds
```

## Pipeline

All commands are subcommands of `stgt`; `stgt <command> --help` lists the options.
Configuration values can be overridden with `--set key=value`.

1. **Check the data and extract ERA5 to the stations** (bilinear interpolation):

   ```bash
   stgt check-data
   stgt extract-era5
   stgt show-era5 --station <location_id>     # optional check against the grid
   ```

2. **Chronological split** (70/15/15, no shuffling) and **graph construction**.
   `--grid` builds every lambda x sigma_d combination in `graph.grid`:

   ```bash
   stgt split
   stgt build-graph --grid
   stgt show-graph --tag grid_l025_s150 --plot
   ```

3. **Preprocessing**: station-median imputation of the inputs (statistics from
   the training partition only), z-score normalisation, cyclic time features and
   missing-value masks. The PM2.5 target is never imputed.

   ```bash
   stgt preprocess
   ```

4. **Training** (Google Colab, see `notebooks/train_colab.ipynb`). Runs are
   defined in plan files and run in parallel on one GPU:

   ```bash
   stgt queue configs/plans/phase1_grid.txt --precision bf16 \
       --checkpoint-dir runs --results-dir results_val --logs-dir logs
   ```

   - Phase 1 (`phase1_grid.txt`): lambda x sigma_d grid on validation. Selected
     graph: `grid_l025_s150` (lambda = 0.25, sigma_d = 150 km).
   - Phase 2 (`phase2_tuning.txt`): STGT hyperparameters and inputs. Selected
     change: drop `day_of_year`.
   - Phase 3 (`phase3_main.txt`): final STGT, baselines and ablations, seeds 0-2.
     The paper configuration is

     ```bash
     --var GRAPH=grid_l025_s150 --var GEO=grid_l100_s150 --var HP= \
     --var "FEAT=--set features.temporal_cyclic=[hour_of_day,day_of_week]"
     ```

   - Step A (`step_a.txt`, `step_a_root.txt`): `day_of_year` check over seeds and
     the "-root" graph baselines.

   A single run can also be trained directly, e.g.

   ```bash
   stgt --set features.temporal_cyclic=[hour_of_day,day_of_week] \
       train --name stgt_hybrid_s0 --graph grid_l025_s150 --seed 0 \
       --device cuda --precision bf16
   ```

   `--set` and `--config` belong to `stgt` itself and go before the subcommand
   (`stgt queue` moves them there automatically).

5. **Evaluation**: MAE and RMSE per horizon, Macro-MAE (mean MAE over the five
   horizons), per country, per station and on the upper decile of PM2.5
   (>= 27.0 µg/m³, the 90th percentile of the training partition).

   ```bash
   stgt evaluate --model persistence --subset val
   stgt evaluate --run stgt_hybrid_s0 --subset val
   stgt summarize stgt_hybrid_s0 stgt_hybrid_s1 stgt_hybrid_s2 --subset val
   stgt compare --a stgt_hybrid_s0 --b gru_s0 --subset val     # paired block bootstrap
   ```

   The test set requires `--allow-test` and was evaluated once, after all
   modelling decisions were frozen.

6. **Hold-out period** (October - December 2025): `stgt holdout-build` builds the
   data for the later period with the frozen preprocessing statistics and runs
   validation gates; `notebooks/holdout_colab.ipynb` evaluates the frozen
   checkpoints. Building the hold-out data needs the raw OpenAQ and ERA5 files
   for that period (`holdout.acquisition_data_dir`).

## Models

| Name in the code | Model in the paper |
|---|---|
| `stgt` (`--variant hybrid`) | STGT Hybrid |
| `stgt --variant geo / pm` | Geo-only (lambda = 1) / PM-only (lambda = 0) graph |
| `stgt --variant nograph` | NoGraph, identical to the Temporal Transformer baseline |
| `stgt --variant noedgebias` | graph used as a mask only (beta = 0) |
| `stgt --variant notemporal` | without the Temporal Transformer |
| `gru` | GRU |
| `stgcn` | STGCN |
| `gcngru` | T-GCN |
| `stgcn`, `gcngru` with `--set model.gcn_root=true` | STGCN-root, T-GCN-root |
| `stgt evaluate --model persistence` | Persistence |

The "-root" variants give the node itself a separate weight in the graph
convolution; they are the main graph baselines in the paper. Without it
(`gcn_root=false`) the models follow their original formulation.

## Results

| Folder | Content |
|---|---|
| `results/graph/` | the selected hybrid graph `grid_l025_s150` (adjacency matrix and metadata) |
| `results/validation/` | per-run and per-epoch validation metrics of phases 1-3, the phase 3 summary over three seeds, paired bootstrap on validation |
| `results/test/` | test metrics per run, summary over three seeds, paired bootstrap STGT Hybrid vs each model per seed |
| `results/holdout/` | hold-out evaluation (October - December 2025) |

Metrics are in µg/m³. In the bootstrap files `a` is STGT Hybrid, `b` the
comparator, `diff_*` = a - b (negative means STGT Hybrid is better), and
`significant` means the 95% confidence interval excludes zero.

## Citation

If you use this code, please cite the paper (reference to be added on publication).
