# Paper Artifact Note

This note lists the exact local artifacts used to build the paper draft in `paper/main.tex`.

## Result Folders Used

- `results/learned_coordinates_seed42_20260331_110735`
- `results/continuous_benchmark_full/probability`
- `results/continuous_benchmark_full/single_scale`
- `results/continuous_staged_dual_branch_full`
- `results/continuous_staged_dual_branch_tail`
- `results/continuous_branch_union_full`
- `results/continuous_regime_gate_full`
- `results/real_datasets_20260331_000634`
- `results/real_datasets_20260331_001541`
- `results/real_datasets_20260331_002059`
- `results/real_datasets_20260331_111213`
- `results/real_datasets_20260331_121514`
- `results/real_datasets_20260331_125003`
- `results/real_datasets_20260331_odecomp_probability`
- `results/real_datasets_20260331_odecomp_single_scale`
- `results/real_datasets_20260331_odecomp_light_multiscale`
- `results/real_datasets_20260331_120311`
- `results/real_datasets_20260331_151253`

## Metrics Files Used

- Synthetic summary numbers: `results/learned_coordinates_seed42_20260331_110735/summary_metrics_aggregate.csv`
- Synthetic curves: `results/learned_coordinates_seed42_20260331_110735/tradeoff_curves_aggregate.csv`
- Continuous benchmark baseline AUCs: `results/continuous_benchmark_full/probability/summary_table.csv`
- Continuous benchmark target leaves: `results/continuous_benchmark_full/probability/rescore/target_sensitivity_aggregate.csv`
- Continuous benchmark clipped area: `results/continuous_benchmark_full/probability/rescore/curve_area_aggregate.csv`
- Single-scale target leaves and clipped area: `results/continuous_benchmark_full/single_scale/rescore/target_sensitivity_aggregate.csv`, `results/continuous_benchmark_full/single_scale/rescore/curve_area_aggregate.csv`
- Staged comparison numbers: `results/continuous_staged_dual_branch_full/staged_dual_branch_comparison.csv`, `results/continuous_staged_dual_branch_tail/staged_dual_branch_comparison.csv`
- Branch-union comparison numbers: `results/continuous_branch_union_full/objective_branch_union_comparison.csv`
- Scalar-gate target leaves: `results/continuous_regime_gate_full/rescore/target_sensitivity_aggregate.csv`
- Mechanistic gain shares: `results/continuous_benchmark_full/probability/feature_family_gain_share_aggregate.csv`, `results/continuous_benchmark_full/single_scale/feature_family_gain_share_aggregate.csv`, `results/continuous_branch_union_full/feature_family_gain_share_aggregate.csv`
- Mixed-data target leaves and area: `results/real_datasets_20260331_120311/rescore/target_sensitivity_aggregate.csv`, `results/real_datasets_20260331_120311/rescore/curve_area_aggregate.csv`, `results/real_datasets_20260331_151253/rescore/target_sensitivity_aggregate.csv`, `results/real_datasets_20260331_151253/rescore/curve_area_aggregate.csv`
- Development-path narrative numbers: `headline_results.md` files under the append, numeric-remap, teacher-heavy, two-view, and ODE comparison runs listed above

## Extracted Numbers by Paper Component

- Synthetic benchmark table and Figure 2 use exact AUC and target-leaf values from `summary_metrics_aggregate.csv` and curve traces from `tradeoff_curves_aggregate.csv`.
- The 7-dataset continuous benchmark table uses raw AUC from `continuous_benchmark_full/probability/summary_table.csv`, L98 target leaves from the probability and single-scale rescore CSVs, and staged L98 values from the staged comparison CSVs.
- The mixed-data extension table uses adult and credit-g L98 values from the one-hot numeric-remap and atlas rescore CSVs.
- The ablation table uses L98 values from the probability, scalar-gate, branch-union, and staged comparison CSVs.
- The mechanism table and Figure 5 use feature-family gain-share aggregates and branch-share aggregates from the probability, single-scale, and branch-union runs.

## Missing Pieces

- No completed held-out result directory matching `results/continuous_heldout_pack_*` was found locally.
- The frozen held-out dataset list is recoverable from `run_continuous_heldout_pack.py`, but the quantitative held-out comparison files (`heldout_comparison.csv`, `heldout_default_decision.json`) are missing.
- The scalar-gate run contains `loss_gate_lambda` history for a scalar interpolation objective, but no routing-based usage artifact; `gate_usage_by_seed.csv` records only dataset/seed presence, so the paper should not claim expert routing.
- No statistical significance tests were found in the repo artifacts. The paper draft leaves those as TODO items.
