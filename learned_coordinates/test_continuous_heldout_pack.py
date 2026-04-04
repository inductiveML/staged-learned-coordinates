from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from learned_coordinates.common import DatasetBundle, SplitData
from learned_coordinates.run_continuous_heldout_pack import (
    HELDOUT_DATASET_SPECS,
    _run_single_scale_teacher_remap,
    build_arg_parser,
    run,
)


def _write_fake_method_artifacts(
    run_dir: Path,
    dataset_keys: list[str],
    method_payloads: dict[str, dict[str, dict[str, float]]],
) -> pd.DataFrame:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "rescore").mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, float | str]] = []
    target_rows: list[dict[str, float | str]] = []
    prefix_rows: list[dict[str, float | str]] = []
    area_rows: list[dict[str, float | str]] = []
    for dataset_key in dataset_keys:
        for method, payload in method_payloads[dataset_key].items():
            summary_rows.append(
                {
                    "dataset": dataset_key,
                    "method": method,
                    "test_auc_mean": payload["final_auc"],
                }
            )
            target_rows.extend(
                [
                    {
                        "dataset": dataset_key,
                        "method": method,
                        "anchor": "raw_xgb",
                        "target_fraction": 0.95,
                        "target_leaves_mean": payload["target_95"],
                        "reached_target_rate": payload["reach_95"],
                    },
                    {
                        "dataset": dataset_key,
                        "method": method,
                        "anchor": "raw_xgb",
                        "target_fraction": 0.98,
                        "target_leaves_mean": payload["target_98"],
                        "reached_target_rate": payload["reach_98"],
                    },
                    {
                        "dataset": dataset_key,
                        "method": method,
                        "anchor": "raw_xgb",
                        "target_fraction": 0.99,
                        "target_leaves_mean": payload["target_99"],
                        "reached_target_rate": payload["reach_99"],
                    },
                ]
            )
            for leaf_budget in (16, 32, 64, 128):
                prefix_rows.append(
                    {
                        "dataset": dataset_key,
                        "method": method,
                        "prefix_leaf_budget": leaf_budget,
                        "test_auc_at_budget_mean": payload[f"auc_at_{leaf_budget}"],
                    }
                )
            area_rows.append(
                {
                    "dataset": dataset_key,
                    "method": method,
                    "mean_auc_over_prefix_leaves_128_mean": payload["clipped_128_area"],
                    "mean_auc_over_prefix_leaves_full_mean": payload["full_curve_area"],
                }
            )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(run_dir / "summary_table.csv", index=False)
    pd.DataFrame(target_rows).to_csv(run_dir / "rescore" / "target_sensitivity_aggregate.csv", index=False)
    pd.DataFrame(prefix_rows).to_csv(run_dir / "rescore" / "prefix_auc_aggregate.csv", index=False)
    pd.DataFrame(area_rows).to_csv(run_dir / "rescore" / "curve_area_aggregate.csv", index=False)
    return summary_df


class HeldoutPackRunTests(unittest.TestCase):
    def test_run_orchestrates_frozen_pack_and_applies_catastrophic_gate(self) -> None:
        dataset_keys = [spec.key for spec in HELDOUT_DATASET_SPECS]
        probability_calls: list[argparse.Namespace] = []
        staged_calls: list[argparse.Namespace] = []
        branch_union_calls: list[argparse.Namespace] = []
        teacher_remap_calls: list[dict[str, object]] = []

        probability_metrics = {
            dataset_key: {
                "raw_xgb": {
                    "final_auc": 0.80,
                    "target_95": 90.0,
                    "target_98": 140.0,
                    "target_99": 220.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.70,
                    "auc_at_32": 0.74,
                    "auc_at_64": 0.77,
                    "auc_at_128": 0.79,
                    "clipped_128_area": 0.760,
                    "full_curve_area": 0.775,
                },
                "budget_xgb": {
                    "final_auc": 0.84,
                    "target_95": 60.0,
                    "target_98": 95.0,
                    "target_99": 150.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.75,
                    "auc_at_32": 0.79,
                    "auc_at_64": 0.82,
                    "auc_at_128": 0.83,
                    "clipped_128_area": 0.805,
                    "full_curve_area": 0.820,
                },
                "learned_transform": {
                    "final_auc": 0.90 + 0.01 * idx,
                    "target_95": 25.0,
                    "target_98": 50.0 + 5.0 * idx,
                    "target_99": 120.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.84,
                    "auc_at_32": 0.86,
                    "auc_at_64": 0.88,
                    "auc_at_128": 0.89,
                    "clipped_128_area": 0.860 + 0.01 * idx,
                    "full_curve_area": 0.875 + 0.01 * idx,
                },
            }
            for idx, dataset_key in enumerate(dataset_keys)
        }
        staged_metrics = {
            dataset_keys[0]: {
                "staged_t8_teacher_remap": {
                    "final_auc": 0.901,
                    "target_95": 24.0,
                    "target_98": 45.0,
                    "target_99": 118.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.845,
                    "auc_at_32": 0.865,
                    "auc_at_64": 0.885,
                    "auc_at_128": 0.892,
                    "clipped_128_area": 0.871,
                    "full_curve_area": 0.881,
                }
            },
            dataset_keys[1]: {
                "staged_t8_teacher_remap": {
                    "final_auc": 0.911,
                    "target_95": 24.0,
                    "target_98": 50.0,
                    "target_99": 118.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.845,
                    "auc_at_32": 0.865,
                    "auc_at_64": 0.885,
                    "auc_at_128": 0.892,
                    "clipped_128_area": 0.881,
                    "full_curve_area": 0.891,
                }
            },
            dataset_keys[2]: {
                "staged_t8_teacher_remap": {
                    "final_auc": 0.922,
                    "target_95": 24.0,
                    "target_98": 55.0,
                    "target_99": 118.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.845,
                    "auc_at_32": 0.865,
                    "auc_at_64": 0.885,
                    "auc_at_128": 0.892,
                    "clipped_128_area": 0.891,
                    "full_curve_area": 0.901,
                }
            },
            dataset_keys[3]: {
                "staged_t8_teacher_remap": {
                    "final_auc": 0.910,
                    "target_95": 24.0,
                    "target_98": 60.0,
                    "target_99": 118.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.845,
                    "auc_at_32": 0.865,
                    "auc_at_64": 0.885,
                    "auc_at_128": 0.892,
                    "clipped_128_area": 0.900,
                    "full_curve_area": 0.910,
                }
            },
        }
        single_scale_metrics = {
            dataset_key: {
                "single_scale_teacher_remap": {
                    "final_auc": 0.88,
                    "target_95": 30.0,
                    "target_98": 70.0,
                    "target_99": 140.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.82,
                    "auc_at_32": 0.84,
                    "auc_at_64": 0.86,
                    "auc_at_128": 0.87,
                    "clipped_128_area": 0.845,
                    "full_curve_area": 0.855,
                }
            }
            for dataset_key in dataset_keys
        }
        branch_union_metrics = {
            dataset_key: {
                "branch_union": {
                    "final_auc": 0.91,
                    "target_95": 22.0,
                    "target_98": 42.0,
                    "target_99": 108.0,
                    "reach_95": 1.0,
                    "reach_98": 1.0,
                    "reach_99": 1.0,
                    "auc_at_16": 0.85,
                    "auc_at_32": 0.87,
                    "auc_at_64": 0.89,
                    "auc_at_128": 0.90,
                    "clipped_128_area": 0.875,
                    "full_curve_area": 0.885,
                }
            }
            for dataset_key in dataset_keys
        }

        def fake_run_real(args: argparse.Namespace):
            probability_calls.append(args)
            results_dir = Path(args.results_dir)
            results_dir.mkdir(parents=True, exist_ok=True)
            if results_dir.name == "probability_remap":
                summary_df = _write_fake_method_artifacts(results_dir, dataset_keys, probability_metrics)
            else:
                summary_df = pd.DataFrame({"dataset": dataset_keys, "method": ["learned_transform"] * len(dataset_keys)})
            return {"summary_table": summary_df}

        def fake_run_staged(args: argparse.Namespace):
            staged_calls.append(args)
            summary_df = _write_fake_method_artifacts(Path(args.results_dir), dataset_keys, staged_metrics)
            return {"summary_table": summary_df}

        def fake_run_single_scale_teacher_remap(**kwargs):
            teacher_remap_calls.append(kwargs)
            summary_df = _write_fake_method_artifacts(kwargs["run_dir"], dataset_keys, single_scale_metrics)
            return {"summary_table": summary_df}

        def fake_run_branch_union(args: argparse.Namespace):
            branch_union_calls.append(args)
            summary_df = _write_fake_method_artifacts(Path(args.results_dir), dataset_keys, branch_union_metrics)
            return {"summary_table": summary_df}

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "learned_coordinates.run_continuous_heldout_pack.run_real",
            side_effect=fake_run_real,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.rescore_real_run",
            return_value={},
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.run_staged_dual_branch",
            side_effect=fake_run_staged,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack._run_single_scale_teacher_remap",
            side_effect=fake_run_single_scale_teacher_remap,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.run_branch_union",
            side_effect=fake_run_branch_union,
        ):
            results = run(build_arg_parser().parse_args(["--results-dir", tmpdir]))

            self.assertEqual(len(probability_calls), 2)
            self.assertEqual(probability_calls[0].datasets, dataset_keys)
            self.assertEqual(probability_calls[0].seeds, [42, 43, 44, 45, 46])
            self.assertEqual(probability_calls[0].methods, ["raw_xgb", "budget_xgb", "learned_transform"])
            self.assertFalse(probability_calls[0].allow_multiclass_reduction)
            self.assertEqual(probability_calls[1].methods, ["learned_transform"])

            self.assertEqual(len(staged_calls), 1)
            self.assertEqual(staged_calls[0].datasets, dataset_keys)
            self.assertEqual(staged_calls[0].variants, ["staged_t8_teacher_remap"])
            self.assertFalse(staged_calls[0].allow_multiclass_reduction)

            self.assertEqual(len(branch_union_calls), 1)
            self.assertEqual(branch_union_calls[0].datasets, dataset_keys)
            self.assertFalse(branch_union_calls[0].allow_multiclass_reduction)

            self.assertEqual(len(teacher_remap_calls), 1)
            self.assertEqual(teacher_remap_calls[0]["dataset_keys"], dataset_keys)
            self.assertFalse(teacher_remap_calls[0]["allow_multiclass_reduction"])

            comparison_df = pd.read_csv(Path(tmpdir) / "heldout_comparison.csv")
            self.assertEqual(set(comparison_df["method"]), set({"raw_xgb", "budget_xgb", "probability_remap", "staged_t8_teacher_remap", "single_scale_teacher_remap", "branch_union"}))
            self.assertNotIn("learned_transform", set(comparison_df["method"]))

            with (Path(tmpdir) / "heldout_default_decision.json").open("r", encoding="utf-8") as handle:
                decision = json.load(handle)
            self.assertFalse(bool(decision["default_pass"]))
            self.assertEqual(int(decision["clip128_match_or_better_count"]), 4)
            self.assertEqual(int(decision["target98_match_or_better_count"]), 4)
            self.assertTrue(bool(decision["catastrophic_regression"]))
            self.assertEqual(results["heldout_comparison"]["method"].nunique(), 6)


class SingleScaleTeacherRemapTests(unittest.TestCase):
    def test_single_scale_teacher_remap_uses_only_remap_block(self) -> None:
        dataset_key = HELDOUT_DATASET_SPECS[0].key
        baseline_summary = pd.DataFrame(
            [
                {"dataset": dataset_key, "seed": 42, "method": "raw_xgb", "test_auc": 0.8, "target_auc": 0.8},
                {"dataset": dataset_key, "seed": 42, "method": "budget_xgb", "test_auc": 0.82, "target_auc": 0.8},
            ]
        )
        baseline_tradeoff = pd.DataFrame(
            [
                {"dataset": dataset_key, "seed": 42, "method": "raw_xgb", "boosting_round": 1, "cumulative_leaves": 8, "test_auc": 0.8},
                {"dataset": dataset_key, "seed": 42, "method": "budget_xgb", "boosting_round": 1, "cumulative_leaves": 8, "test_auc": 0.82},
            ]
        )
        fake_bundle = DatasetBundle(
            regime=dataset_key,
            train=SplitData("train", np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), np.array([0, 1], dtype=np.int64)),
            val=SplitData("val", np.array([[5.0, 6.0]], dtype=np.float32), np.array([1], dtype=np.int64)),
            test=SplitData("test", np.array([[7.0, 8.0], [9.0, 10.0]], dtype=np.float32), np.array([0, 1], dtype=np.int64)),
            input_dim=2,
            metadata={"numeric_feature_indices": [0, 1]},
        )

        train_capture: dict[str, np.ndarray] = {}
        test_capture: dict[str, np.ndarray] = {}

        class _FakeBooster:
            def save_model(self, path: str) -> None:
                Path(path).write_text("{}", encoding="utf-8")

        class _FakeModel:
            def get_booster(self) -> _FakeBooster:
                return _FakeBooster()

        def fake_fit_xgb_classifier(train_features, *args, **kwargs):
            train_capture["features"] = np.array(train_features, copy=True)
            return _FakeModel()

        def fake_summarize_model_performance(model, *, test_features, **kwargs):
            test_capture["features"] = np.array(test_features, copy=True)
            return (
                {
                    "regime": dataset_key,
                    "method": "single_scale_teacher_remap",
                    "test_auc": 0.9,
                    "test_accuracy": 0.8,
                    "total_leaves": 16.0,
                    "avg_tree_depth": 2.0,
                    "feature_usage_entropy": 0.5,
                    "n_split_features": 2.0,
                    "rounds_to_95pct_raw_auc": 1.0,
                    "target_leaves": 16.0,
                    "reached_target": True,
                },
                pd.DataFrame(
                    [
                        {
                            "regime": dataset_key,
                            "method": "single_scale_teacher_remap",
                            "boosting_round": 1,
                            "cumulative_leaves": 16,
                            "test_auc": 0.9,
                        }
                    ]
                ),
            )

        with tempfile.TemporaryDirectory() as tmpdir, patch(
            "learned_coordinates.run_continuous_heldout_pack.load_probability_reference_baselines",
            return_value=(baseline_summary, baseline_tradeoff, {(dataset_key, 42): 0.8}),
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.load_real_dataset",
            return_value=fake_bundle,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.load_transform_checkpoint",
            return_value=(object(), {"input_dim": 2}),
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.transform_features",
            side_effect=[
                np.array([[10.0, 20.0, 100.0, 200.0], [30.0, 40.0, 300.0, 400.0]], dtype=np.float32),
                np.array([[50.0, 60.0, 500.0, 600.0], [70.0, 80.0, 700.0, 800.0]], dtype=np.float32),
            ],
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.fit_xgb_classifier",
            side_effect=fake_fit_xgb_classifier,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.summarize_model_performance",
            side_effect=fake_summarize_model_performance,
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.compute_feature_family_gain_shares",
            return_value={"gain_share_teacher_remapped_numeric": 1.0, "gain_share_teacher_lift": 0.0},
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack._summary_metric_aggregate",
            return_value=pd.DataFrame([{"regime": dataset_key, "method": "single_scale_teacher_remap", "n_seeds": 1, "test_auc_mean": 0.9}]),
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack._tradeoff_curve_aggregate",
            return_value=pd.DataFrame(),
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack._compute_raw_target_prefix",
            return_value=(pd.DataFrame(), pd.DataFrame()),
        ), patch(
            "learned_coordinates.run_continuous_heldout_pack.rescore_real_run",
            return_value={},
        ):
            _run_single_scale_teacher_remap(
                run_dir=Path(tmpdir),
                dataset_keys=[dataset_key],
                seeds=[42],
                probability_reference_dir=Path(tmpdir) / "probability",
                teacher_reference_dir=Path(tmpdir) / "teacher",
                tree_budget=50,
                tree_depth=4,
                learning_rate=0.1,
                tree_method="approx",
                n_jobs=1,
                batch_size=1024,
                device="cpu",
                allow_multiclass_reduction=False,
            )

        np.testing.assert_array_equal(
            train_capture["features"],
            np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            test_capture["features"],
            np.array([[50.0, 60.0], [70.0, 80.0]], dtype=np.float32),
        )


if __name__ == "__main__":
    unittest.main()
