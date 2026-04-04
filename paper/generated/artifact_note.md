# Paper Artifact Note

This note records the local run directories used the last time `paper/prepare_artifacts.py` was executed.
Experiment outputs are generated locally and ignored by git; this file is only a provenance snapshot for the generated paper assets.

## Resolved Inputs

- Synthetic benchmark: `learned_coordinates_seed42_20260331_110735`
- Continuous benchmark probability arm: `continuous_benchmark_full/probability`
- Continuous benchmark single-scale arm: `continuous_benchmark_full/single_scale`
- Staged dual-branch full run: `continuous_staged_dual_branch_full`
- Staged dual-branch tail run: `continuous_staged_dual_branch_tail`
- Branch-union run: `continuous_branch_union_full`
- Scalar-gate run: `continuous_regime_gate_full`
- Mixed numeric-remap run: `real_datasets_20260331_120311`
- Mixed atlas-remap run: `real_datasets_20260331_151253`

## Regeneration

- Recreate or refresh local runs with the scripts under `learned_coordinates/`.
- Rebuild the paper assets with `uv run python paper/prepare_artifacts.py`.
- Override discovery with `--synthetic-dir`, `--continuous-benchmark-dir`, `--staged-full-dir`, `--staged-tail-dir`, `--branch-union-dir`, `--scalar-gate-dir`, `--mixed-numeric-dir`, or `--mixed-atlas-dir` when you want to pin specific local runs.

## Missing Pieces

- Held-out validation remains a placeholder until a local `continuous_heldout_pack_*` run is available.
- The scalar-gate benchmark reports scalar interpolation weights, not expert-routing behavior.
- This script does not generate statistical significance tests.
