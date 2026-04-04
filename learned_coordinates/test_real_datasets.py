from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from learned_coordinates.common import DatasetBundle, SplitData
from learned_coordinates.data.generators import generate_dataset
from learned_coordinates.data.real_datasets import load_real_dataset, select_continuous_validation_specs
from learned_coordinates.run_real import _dataset_seed

XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None


class _FakeOpenMLDataset:
    def __init__(self, features, labels, attribute_names, categorical_indicator) -> None:
        self._features = features
        self._labels = labels
        self._attribute_names = attribute_names
        self._categorical_indicator = categorical_indicator
        self.default_target_attribute = "target"

    def get_data(self, *, target: str, dataset_format: str = "dataframe"):
        return self._features, self._labels, self._categorical_indicator, self._attribute_names


class RealDatasetLoaderTests(unittest.TestCase):
    def test_dataset_seed_is_stable_for_dataset_identity(self) -> None:
        self.assertEqual(_dataset_seed(42, "vehicle"), _dataset_seed(42, "vehicle"))
        self.assertEqual(_dataset_seed(42, "adult"), 42 + 1009 * 1590)
        self.assertNotEqual(_dataset_seed(42, "adult"), _dataset_seed(42, "vehicle"))

    def test_openml_loader_handles_mixed_types_multiclass_and_caps(self) -> None:
        import pandas as pd

        rng = np.random.default_rng(7)
        rows = 360
        features = pd.DataFrame(
            {
                "num_0": rng.normal(size=rows),
                "num_1": rng.normal(size=rows),
                "cat_0": rng.choice(["low", "med", "high", None], size=rows, p=[0.3, 0.3, 0.3, 0.1]),
                "cat_1": rng.choice(["a", "b", "c"], size=rows),
            }
        )
        features.loc[::11, "num_0"] = np.nan
        labels = np.array(["class_a"] * 150 + ["class_b"] * 130 + ["class_c"] * 80, dtype=object)
        categorical_indicator = [False, False, True, True]
        fake_dataset = _FakeOpenMLDataset(features, labels, list(features.columns), categorical_indicator)
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(get_dataset=lambda _: fake_dataset))

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml):
            bundle = load_real_dataset(
                "adult",
                seed=13,
                max_train_size=60,
                max_val_size=20,
                max_test_size=20,
                subsample_threshold=100,
            )

        self.assertEqual(bundle.train.features.shape, (60, 4))
        self.assertEqual(bundle.val.features.shape, (20, 4))
        self.assertEqual(bundle.test.features.shape, (20, 4))
        self.assertEqual(bundle.input_dim, 4)
        self.assertEqual(bundle.train.features.dtype, np.float32)
        self.assertEqual(bundle.train.labels.dtype, np.int64)
        self.assertTrue(np.isfinite(bundle.train.features).all())
        self.assertAlmostEqual(float(bundle.train.features[:, 0].mean()), 0.0, places=5)
        self.assertTrue(set(np.unique(bundle.train.labels)).issubset({0, 1}))
        self.assertTrue(bool(bundle.metadata["multiclass_reduced"]))
        self.assertTrue(bool(bundle.metadata["downsampled"]))
        self.assertEqual(bundle.metadata["selected_target_labels"], ["class_a", "class_b"])
        self.assertEqual(bundle.metadata["numeric_feature_indices"], [0, 1])
        self.assertEqual(bundle.metadata["categorical_feature_indices"], [2, 3])

    def test_openml_loader_rejects_multiclass_when_reduction_disabled(self) -> None:
        import pandas as pd

        rng = np.random.default_rng(13)
        rows = 180
        features = pd.DataFrame(
            {
                "num_0": rng.normal(size=rows),
                "num_1": rng.normal(size=rows),
            }
        )
        labels = np.array(["class_a"] * 70 + ["class_b"] * 60 + ["class_c"] * 50, dtype=object)
        categorical_indicator = [False, False]
        fake_dataset = _FakeOpenMLDataset(features, labels, list(features.columns), categorical_indicator)
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(get_dataset=lambda _: fake_dataset))

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml):
            with self.assertRaisesRegex(ValueError, "multiclass reduction is disabled"):
                load_real_dataset(
                    "adult",
                    seed=19,
                    allow_multiclass_reduction=False,
                )

    def test_openml_loader_one_hot_encodes_categoricals_and_keeps_numeric_block_first(self) -> None:
        import pandas as pd

        rng = np.random.default_rng(11)
        rows = 240
        features = pd.DataFrame(
            {
                "num_0": rng.normal(size=rows),
                "cat_0": rng.choice(["low", "med", "high"], size=rows),
                "num_1": rng.normal(size=rows),
                "cat_1": rng.choice(["a", "b"], size=rows),
            }
        )
        labels = np.array(["yes"] * 120 + ["no"] * 120, dtype=object)
        categorical_indicator = [False, True, False, True]
        fake_dataset = _FakeOpenMLDataset(features, labels, list(features.columns), categorical_indicator)
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(get_dataset=lambda _: fake_dataset))

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml):
            bundle = load_real_dataset(
                "credit_g",
                seed=17,
                max_train_size=80,
                max_val_size=20,
                max_test_size=20,
                subsample_threshold=100,
                categorical_encoding="one_hot",
            )

        self.assertEqual(bundle.train.features.shape[0], 80)
        self.assertEqual(bundle.val.features.shape[0], 20)
        self.assertEqual(bundle.test.features.shape[0], 20)
        self.assertEqual(bundle.metadata["categorical_encoding"], "one_hot")
        self.assertEqual(bundle.metadata["numeric_feature_indices"], [0, 1])
        self.assertEqual(bundle.metadata["one_hot_feature_count"], 5)
        self.assertEqual(bundle.input_dim, 7)
        categorical_slice = bundle.train.features[:, 2:]
        self.assertTrue(np.isfinite(bundle.train.features).all())
        self.assertTrue(np.all(np.logical_or(np.isclose(categorical_slice, 0.0), np.isclose(categorical_slice, 1.0))))
        self.assertAlmostEqual(float(bundle.train.features[:, 0].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(bundle.train.features[:, 1].mean()), 0.0, places=5)

    def test_select_continuous_validation_specs_filters_and_sorts_metadata(self) -> None:
        import pandas as pd

        catalog = pd.DataFrame(
            [
                {
                    "did": 44,
                    "name": "spambase",
                    "NumberOfClasses": 2,
                    "NumberOfInstances": 4601.0,
                    "NumberOfFeatures": 58.0,
                    "MinorityClassSize": 1813.0,
                    "NumberOfNumericFeatures": 57.0,
                    "NumberOfSymbolicFeatures": 1.0,
                },
                {
                    "did": 715,
                    "name": "fri_c3_1000_25",
                    "NumberOfClasses": 2,
                    "NumberOfInstances": 1000.0,
                    "NumberOfFeatures": 26.0,
                    "MinorityClassSize": 443.0,
                    "NumberOfNumericFeatures": 25.0,
                    "NumberOfSymbolicFeatures": 1.0,
                },
                {
                    "did": 1053,
                    "name": "jm1",
                    "NumberOfClasses": 2,
                    "NumberOfInstances": 10885.0,
                    "NumberOfFeatures": 22.0,
                    "MinorityClassSize": 2106.0,
                    "NumberOfNumericFeatures": 21.0,
                    "NumberOfSymbolicFeatures": 1.0,
                },
                {
                    "did": 1494,
                    "name": "qsar-biodeg",
                    "NumberOfClasses": 2,
                    "NumberOfInstances": 1055.0,
                    "NumberOfFeatures": 42.0,
                    "MinorityClassSize": 356.0,
                    "NumberOfNumericFeatures": 41.0,
                    "NumberOfSymbolicFeatures": 1.0,
                },
            ]
        )
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(list_datasets=lambda output_format="dataframe": catalog))

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml):
            specs, selected_df = select_continuous_validation_specs(additional_count=2, exclude_dataset_ids={1494})

        self.assertEqual([spec.openml_id for spec in specs], [44, 1053])
        self.assertEqual(selected_df["openml_id"].tolist(), [44, 1053])
        self.assertTrue(all(spec.group == "continuous_validation" for spec in specs))

    def test_select_continuous_validation_specs_strict_preprocessing_uses_ascending_ids_and_excludes_current_pack(self) -> None:
        import pandas as pd

        catalog = pd.DataFrame(
            [
                {"did": 44, "name": "spambase", "NumberOfClasses": 2, "NumberOfInstances": 4601.0, "NumberOfFeatures": 58.0, "MinorityClassSize": 1813.0, "NumberOfNumericFeatures": 57.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 54, "name": "vehicle", "NumberOfClasses": 2, "NumberOfInstances": 846.0, "NumberOfFeatures": 18.0, "MinorityClassSize": 199.0, "NumberOfNumericFeatures": 18.0, "NumberOfSymbolicFeatures": 0.0},
                {"did": 350, "name": "webdata_wXa", "NumberOfClasses": 2, "NumberOfInstances": 5000.0, "NumberOfFeatures": 10.0, "MinorityClassSize": 2000.0, "NumberOfNumericFeatures": 10.0, "NumberOfSymbolicFeatures": 0.0},
                {"did": 734, "name": "ailerons", "NumberOfClasses": 2, "NumberOfInstances": 13750.0, "NumberOfFeatures": 41.0, "MinorityClassSize": 6740.0, "NumberOfNumericFeatures": 40.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 752, "name": "puma32H", "NumberOfClasses": 2, "NumberOfInstances": 8192.0, "NumberOfFeatures": 33.0, "MinorityClassSize": 4096.0, "NumberOfNumericFeatures": 32.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 761, "name": "cpu_act", "NumberOfClasses": 2, "NumberOfInstances": 8192.0, "NumberOfFeatures": 22.0, "MinorityClassSize": 4096.0, "NumberOfNumericFeatures": 21.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 833, "name": "bank32nh", "NumberOfClasses": 2, "NumberOfInstances": 8192.0, "NumberOfFeatures": 33.0, "MinorityClassSize": 2543.0, "NumberOfNumericFeatures": 32.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1053, "name": "jm1", "NumberOfClasses": 2, "NumberOfInstances": 10885.0, "NumberOfFeatures": 22.0, "MinorityClassSize": 2106.0, "NumberOfNumericFeatures": 21.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1067, "name": "kc1", "NumberOfClasses": 2, "NumberOfInstances": 2109.0, "NumberOfFeatures": 22.0, "MinorityClassSize": 326.0, "NumberOfNumericFeatures": 21.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1116, "name": "musk", "NumberOfClasses": 2, "NumberOfInstances": 6598.0, "NumberOfFeatures": 168.0, "MinorityClassSize": 1017.0, "NumberOfNumericFeatures": 166.0, "NumberOfSymbolicFeatures": 2.0},
                {"did": 1120, "name": "MagicTelescope", "NumberOfClasses": 2, "NumberOfInstances": 19020.0, "NumberOfFeatures": 11.0, "MinorityClassSize": 6688.0, "NumberOfNumericFeatures": 10.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1489, "name": "PhonemeSpectra", "NumberOfClasses": 2, "NumberOfInstances": 5404.0, "NumberOfFeatures": 6.0, "MinorityClassSize": 1586.0, "NumberOfNumericFeatures": 5.0, "NumberOfSymbolicFeatures": 1.0},
            ]
        )
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(list_datasets=lambda output_format="dataframe": catalog))
        seen_ids: list[int] = []

        def fake_preprocess(spec, **kwargs):
            seen_ids.append(spec.openml_id)
            return object()

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml), patch(
            "learned_coordinates.data.real_datasets._load_real_dataset_from_spec",
            side_effect=fake_preprocess,
        ):
            specs, selected_df = select_continuous_validation_specs(
                additional_count=4,
                exclude_dataset_ids={44, 54, 350, 734, 752, 761, 1120, 1489},
                strict_preprocessing=True,
            )

        self.assertEqual(seen_ids, [833, 1053, 1067, 1116])
        self.assertEqual([spec.openml_id for spec in specs], [833, 1053, 1067, 1116])
        self.assertEqual(selected_df["openml_id"].tolist(), [833, 1053, 1067, 1116])

    def test_select_continuous_validation_specs_strict_preprocessing_skips_failures(self) -> None:
        import pandas as pd

        catalog = pd.DataFrame(
            [
                {"did": 833, "name": "bank32nh", "NumberOfClasses": 2, "NumberOfInstances": 8192.0, "NumberOfFeatures": 33.0, "MinorityClassSize": 2543.0, "NumberOfNumericFeatures": 32.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1053, "name": "jm1", "NumberOfClasses": 2, "NumberOfInstances": 10885.0, "NumberOfFeatures": 22.0, "MinorityClassSize": 2106.0, "NumberOfNumericFeatures": 21.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1067, "name": "kc1", "NumberOfClasses": 2, "NumberOfInstances": 2109.0, "NumberOfFeatures": 22.0, "MinorityClassSize": 326.0, "NumberOfNumericFeatures": 21.0, "NumberOfSymbolicFeatures": 1.0},
                {"did": 1116, "name": "musk", "NumberOfClasses": 2, "NumberOfInstances": 6598.0, "NumberOfFeatures": 168.0, "MinorityClassSize": 1017.0, "NumberOfNumericFeatures": 166.0, "NumberOfSymbolicFeatures": 2.0},
            ]
        )
        fake_openml = SimpleNamespace(datasets=SimpleNamespace(list_datasets=lambda output_format="dataframe": catalog))
        seen_ids: list[int] = []

        def fake_preprocess(spec, **kwargs):
            seen_ids.append(spec.openml_id)
            if spec.openml_id in {833, 1067}:
                raise ValueError("preprocessing failed")
            return object()

        with patch("learned_coordinates.data.real_datasets.require_openml", return_value=fake_openml), patch(
            "learned_coordinates.data.real_datasets._load_real_dataset_from_spec",
            side_effect=fake_preprocess,
        ):
            specs, selected_df = select_continuous_validation_specs(
                additional_count=2,
                strict_preprocessing=True,
            )

        self.assertEqual(seen_ids, [833, 1053, 1067, 1116])
        self.assertEqual([spec.openml_id for spec in specs], [1053, 1116])
        self.assertEqual(selected_df["openml_id"].tolist(), [1053, 1116])


@unittest.skipUnless(XGBOOST_AVAILABLE, "xgboost is required for learned_coordinates real-data smoke tests")
class RealRunSmokeTests(unittest.TestCase):
    def test_run_real_smoke_with_mock_loader_and_skip(self) -> None:
        from learned_coordinates.run_real import run

        def fake_loader(dataset_key: str, *, seed: int, **_: object) -> DatasetBundle:
            if dataset_key == "vehicle":
                raise RuntimeError("simulated download failure")
            base = generate_dataset(
                "rotated_sparse_hyperplane",
                train_size=192,
                val_size=64,
                test_size=64,
                n_features=8,
                seed=seed,
            )
            metadata = dict(base.metadata)
            metadata.update(
                {
                    "dataset_id": 1590,
                    "dataset_name": "adult",
                    "dataset_key": dataset_key,
                    "dataset_group": "likely_neutral",
                    "dataset_group_title": "Likely Neutral",
                }
            )
            return DatasetBundle(
                regime=dataset_key,
                train=SplitData("train", base.train.features, base.train.labels),
                val=SplitData("val", base.val.features, base.val.labels),
                test=SplitData("test", base.test.features, base.test.labels),
                input_dim=base.input_dim,
                metadata=metadata,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("learned_coordinates.run_real.require_openml", return_value=SimpleNamespace()), patch(
                "learned_coordinates.run_real.load_real_dataset",
                side_effect=fake_loader,
            ):
                results = run(
                    argparse.Namespace(
                        datasets=["adult", "vehicle"],
                        methods=["raw_xgb", "budget_xgb", "random_rotation", "pca", "learned_transform", "two_view_refine"],
                        seed=None,
                        seeds=[41, 42],
                        analysis_seed=41,
                        max_train_size=192,
                        max_val_size=64,
                        max_test_size=64,
                        subsample_threshold=500,
                        categorical_encoding="ordinal",
                        n_lift=3,
                        transform_mode="atlas_numeric_remap",
                        atlas_num_experts=3,
                        gate_hidden_dim=32,
                        gate_hidden_layers=2,
                        tree_budget=8,
                        tree_depth=3,
                        tree_method="hist",
                        raw_estimators=20,
                        raw_depth=4,
                        alt_epochs=2,
                        alt_patience=1,
                        surrogate_epochs=2,
                        transform_epochs_per_alt=1,
                        teacher_round_caps=[2, 4],
                        batch_size=64,
                        transform_learning_rate=1e-3,
                        surrogate_learning_rate=1e-3,
                        weight_l2_penalty=1e-4,
                        lifted_l2_penalty=1e-3,
                        lift_diversity_penalty=1e-2,
                        gate_balance_penalty=1e-2,
                        checkpoint_auc_tolerance=1e-3,
                        checkpoint_metric="val_prefix_auc_area",
                        checkpoint_curve_max_leaves=None,
                        checkpoint_target_fraction=0.98,
                        target_auc_fraction=0.95,
                        two_view_prefix_rounds=3,
                        device="cpu",
                        n_jobs=1,
                        results_dir=tmpdir,
                    )
                )

            self.assertFalse(results["summary_table"].empty)
            self.assertFalse(results["aggregate_analysis"].empty)
            self.assertTrue((Path(tmpdir) / "summary_table.csv").exists())
            self.assertTrue((Path(tmpdir) / "aggregate_analysis.csv").exists())
            self.assertTrue((Path(tmpdir) / "headline_results.md").exists())
            self.assertTrue((Path(tmpdir) / "failed_datasets.json").exists())
            self.assertTrue((Path(tmpdir) / "gate_usage_aggregate.csv").exists())
            self.assertTrue((Path(tmpdir) / "per_dataset" / "adult" / "tradeoff_curve.png").exists())
            self.assertTrue((Path(tmpdir) / "per_dataset" / "adult" / "learning_curve.png").exists())
            self.assertTrue((Path(tmpdir) / "per_dataset" / "adult" / "feature_analysis.png").exists())
            self.assertTrue((Path(tmpdir) / "per_dataset" / "adult" / "metrics.json").exists())
            self.assertIn("dataset", results["summary_table"].columns)
            self.assertIn("learned_mean_abs_lift_magnitude_mean", results["aggregate_analysis"].columns)


if __name__ == "__main__":
    unittest.main()
