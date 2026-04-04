# Staged Learned Coordinates

This repository contains the learned-coordinate code, experiment results, and paper draft for:

`Staged Learned Coordinates for Gradient Boosted Trees on Continuous Tabular Data`

The scope is intentionally narrow. The main claim is a robust default recipe for the continuous-tabular slice of boosted-tree problems, centered on complexity-at-target metrics rather than final ensemble size.

## Layout

- `learned_coordinates/`: package code, runners, and tests
- `results/`: checked experiment outputs used by the paper
- `paper/`: arXiv-style LaTeX draft plus generated tables and figures

## Environment

This repo uses a minimal Python project file at the root.

```bash
uv sync
```

## Main commands

Synthetic benchmark:

```bash
uv run python -m learned_coordinates.run
```

Real-data benchmark:

```bash
uv run python -m learned_coordinates.run_real
```

Continuous benchmark comparison:

```bash
uv run python -m learned_coordinates.run_continuous_benchmark
```

Regenerate paper tables and figures:

```bash
uv run python paper/prepare_artifacts.py
```

## Notes

- Results are written under `results/`.
- The paper draft keeps the held-out validation section explicit, but the corresponding completed held-out artifact was not present in the extracted results at the time of extraction, so those numeric cells remain `TODO`.
- The mixed-data section is secondary and should not be read as a universal tabular claim.
