# Hold-out evaluation (1 October - 31 December 2025)

Frozen checkpoints evaluated once on a later period, with the model, graph,
normalisation statistics and the upper-decile threshold (27.0 µg/m³) unchanged.
Produced by `notebooks/holdout_colab.ipynb` on an NVIDIA A100. Values below are
rounded to three decimals; the unrounded per-model summary is
`summary_holdout.csv` (written by the same notebook).

## Composition

- 2,208 hours, 2,161 samples, 1,672 stations.
- Valid targets: 16,004,539 of 18,065,960 (88.6%); persistence: 15,053,074 (83.3%).
- Valid targets per country: Japan 9,345,319 (58.4%), South Korea 6,003,429
  (37.5%), Thailand 655,791 (4.1%).
- Targets >= 27.0 µg/m³ (upper decile of the training partition): 1,273,807 (8.0%).

## Macro-MAE (mean ± SD over three seeds, µg/m³)

| Model | Macro-MAE | Japan | South Korea | Thailand | Upper decile |
|---|---|---|---|---|---|
| STGT Hybrid | 3.872 ± 0.050 | 2.858 | 5.283 | 5.407 | 11.10 |
| Geo-only | 3.885 ± 0.038 | 2.868 | 5.303 | 5.410 | 10.99 |
| PM-only | 3.874 ± 0.051 | 2.860 | 5.284 | 5.406 | 11.08 |
| NoEdgeBias | 3.873 ± 0.051 | 2.858 | 5.284 | 5.407 | 11.10 |
| NoGraph (= Temporal Transformer) | 3.984 ± 0.022 | 2.938 | 5.429 | 5.664 | 11.18 |
| NoTemporal | 3.945 ± 0.044 | 2.917 | 5.385 | 5.430 | 11.36 |
| GRU | 4.015 ± 0.043 | 2.971 | 5.464 | 5.616 | 11.52 |
| STGCN-root | 3.956 ± 0.052 | 2.932 | 5.380 | 5.529 | 11.14 |
| T-GCN-root | 3.950 ± 0.012 | 2.913 | 5.371 | 5.727 | 11.31 |
| STGCN (original formulation) | 4.177 ± 0.012 | 2.985 | 5.710 | 7.144 | 12.18 |
| T-GCN (original formulation) | 4.207 ± 0.039 | 3.021 | 5.729 | 7.188 | 12.17 |
| Persistence (83.3% of targets) | 4.663 | 3.417 | 6.338 | 6.054 | 11.25 |

## MAE per horizon (mean over three seeds, µg/m³)

| Model | 1 h | 3 h | 6 h | 12 h | 24 h |
|---|---|---|---|---|---|
| STGT Hybrid | 2.352 | 3.206 | 3.882 | 4.613 | 5.308 |
| NoGraph | 2.478 | 3.395 | 4.056 | 4.687 | 5.304 |
| NoTemporal | 2.487 | 3.289 | 3.937 | 4.668 | 5.346 |
| GRU | 2.457 | 3.388 | 4.081 | 4.768 | 5.379 |
| STGCN-root | 2.459 | 3.274 | 3.959 | 4.680 | 5.410 |
| T-GCN-root | 2.388 | 3.307 | 4.009 | 4.700 | 5.347 |
| Persistence | 2.453 | 3.745 | 4.816 | 5.806 | 6.495 |

## Paired block bootstrap: STGT Hybrid minus other model

24-hour blocks, 1,000 resamples; * = the 95% CI excludes zero.

| Comparator | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Geo-only | -0.003 | -0.032* | -0.005* |
| PM-only | -0.004* | -0.001 | -0.001 |
| NoEdgeBias | -0.001* | +0.001* | -0.002* |
| NoGraph | -0.047* | -0.147* | -0.142* |
| NoTemporal | -0.031 | -0.159* | -0.031 |
| GRU | -0.076* | -0.239* | -0.114* |
| STGCN-root | -0.060* | -0.165* | -0.029 |
| T-GCN-root | -0.035 | -0.112* | -0.088* |
| STGCN (original formulation) | -0.256* | -0.340* | -0.321* |
| T-GCN (original formulation) | -0.269* | -0.427* | -0.310* |
| Persistence | -0.722* | -0.812* | -0.768* |
