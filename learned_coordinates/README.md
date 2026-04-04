# Learned Coordinates for Tree Ensembles

This experiment tests whether a small learned feature transform can make XGBoost more sample-efficient in tree space by presenting decision boundaries in a better coordinate system.

## What it runs

- `rotated_sparse_hyperplane`
- `ring_vs_center`
- `tree_native_piecewise`

Methods:

- `raw_xgb`
- `budget_xgb`
- `random_rotation`
- `pca`
- `learned_transform`

Outputs are written to the configured run directory.
If you do not pass `--results-dir`, the runner uses its default timestamped output location.
The runner is now multi-seed-first: if you do not pass `--seed` or `--seeds`, it runs seeds `42 43 44 45 46`.

## Commands

Default full run:

```bash
uv run python -m learned_coordinates.run
```

Direct script entry:

```bash
uv run python learned_coordinates/run.py
```

Real OpenML validation:

```bash
uv run python -m learned_coordinates.run_real
```

Small smoke run:

```bash
uv run python -m learned_coordinates.run \
  --seed 42 \
  --train-size 1024 --val-size 256 --test-size 256 \
  --raw-estimators 40 --tree-budget 12 --tree-depth 3 \
  --alt-epochs 2 --alt-patience 1 --surrogate-epochs 2 \
  --transform-epochs-per-alt 1 --batch-size 256
```

Explicit 5-seed run:

```bash
uv run python -m learned_coordinates.run --seeds 42 43 44 45 46
```

Single-seed debug run:

```bash
uv run python -m learned_coordinates.run --seed 42
```

Real-data smoke run:

```bash
uv run python -m learned_coordinates.run_real \
  --datasets adult vehicle \
  --seeds 42 \
  --raw-estimators 40 --tree-budget 12 --tree-depth 3 \
  --alt-epochs 2 --alt-patience 1 --surrogate-epochs 2 \
  --transform-epochs-per-alt 1 --batch-size 256
```

## Main artifacts

- `summary_metrics.csv`
- `summary_metrics_aggregate.csv`
- `tradeoff_curves.csv`
- `tradeoff_curves_aggregate.csv`
- `learned_history.csv`
- `learned_history_aggregate.csv`
- `metadata/seed_<seed>/<regime>.json`
- `figures/<regime>_projection.png`
- `figures/<regime>_tradeoff.png`
- `figures/<regime>_learned_history.png`
- `figures/<regime>_feature_analysis.png`

Real-data run artifacts:

- `summary_table.csv`
- `aggregate_analysis.csv`
- `headline_results.md`
- `per_dataset/<dataset>/tradeoff_curve.png`
- `per_dataset/<dataset>/learning_curve.png`
- `per_dataset/<dataset>/feature_analysis.png`
- `per_dataset/<dataset>/metrics.json`

## Useful knobs

- `--checkpoint-auc-tolerance 5e-4`: select the minimum-leaf checkpoint within this validation-AUC band of the best epoch.
- `--lift-diversity-penalty 5e-3`: encourage learned lifted channels to be less redundant.
- `--lift-diversity-penalty 0.1` on `run_real.py`: stronger real-data diversity regularization default.
- `--subsample-threshold 50000` on `run_real.py`: datasets above this size are capped to 20k train / 5k val / 5k test.
