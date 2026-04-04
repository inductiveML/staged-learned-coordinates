from __future__ import annotations

import argparse
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from learned_coordinates.data.generators import DEFAULT_REGIMES, generate_dataset
from learned_coordinates.models.surrogate import SurrogateMLP, fit_multiscale_margin_surrogate, fit_surrogate
from learned_coordinates.models.transform import TransformNet

XGBOOST_AVAILABLE = importlib.util.find_spec("xgboost") is not None


class GeneratorTests(unittest.TestCase):
    def test_generators_return_expected_shapes_and_dtypes(self) -> None:
        for regime in DEFAULT_REGIMES:
            bundle = generate_dataset(
                regime,
                train_size=128,
                val_size=64,
                test_size=64,
                n_features=10,
                seed=7,
            )
            self.assertEqual(bundle.train.features.shape, (128, 10))
            self.assertEqual(bundle.val.features.shape, (64, 10))
            self.assertEqual(bundle.test.features.shape, (64, 10))
            self.assertEqual(bundle.train.features.dtype, np.float32)
            self.assertEqual(bundle.train.labels.dtype, np.int64)
            self.assertGreater(bundle.train.labels.mean(), 0.1)
            self.assertLess(bundle.train.labels.mean(), 0.9)

    def test_generator_seed_is_reproducible(self) -> None:
        bundle_a = generate_dataset("rotated_sparse_hyperplane", train_size=128, val_size=64, test_size=64, seed=11)
        bundle_b = generate_dataset("rotated_sparse_hyperplane", train_size=128, val_size=64, test_size=64, seed=11)
        self.assertTrue(np.array_equal(bundle_a.train.features, bundle_b.train.features))
        self.assertTrue(np.array_equal(bundle_a.train.labels, bundle_b.train.labels))


class ModelUnitTests(unittest.TestCase):
    def test_transform_net_concatenates_zero_initialized_lift(self) -> None:
        model = TransformNet(input_dim=10, hidden_dim=64, n_hidden_layers=2, n_lift=3)
        sample = torch.randn(8, 10)
        transformed = model(sample)
        self.assertEqual(tuple(transformed.shape), (8, 13))
        self.assertTrue(torch.allclose(transformed[:, :10], sample))
        self.assertLess(float(torch.max(torch.abs(transformed[:, 10:])).detach().item()), 1e-6)

    def test_transform_net_numeric_remap_preserves_non_numeric_block_at_init(self) -> None:
        model = TransformNet(
            input_dim=6,
            hidden_dim=32,
            n_hidden_layers=2,
            n_lift=4,
            transform_mode="numeric_remap",
            numeric_indices=[0, 2, 4],
        )
        sample = torch.randn(8, 6)
        transformed = model(sample)
        self.assertEqual(tuple(transformed.shape), (8, 10))
        self.assertTrue(torch.allclose(transformed[:, :6], sample))
        self.assertLess(float(model.orthogonality_penalty().detach().item()), 1e-8)

    def test_transform_net_atlas_numeric_remap_starts_near_identity_with_uniform_gate(self) -> None:
        model = TransformNet(
            input_dim=6,
            hidden_dim=32,
            n_hidden_layers=2,
            n_lift=4,
            transform_mode="atlas_numeric_remap",
            numeric_indices=[0, 2, 4],
            atlas_num_experts=4,
            gate_hidden_dim=16,
            gate_hidden_layers=2,
        )
        sample = torch.randn(8, 6)
        transformed, aux = model.forward_with_aux(sample)
        self.assertEqual(tuple(transformed.shape), (8, 10))
        self.assertTrue(torch.allclose(transformed[:, :6], sample, atol=1e-6))
        self.assertLess(float(model.orthogonality_penalty().detach().item()), 1e-8)
        gate_probs = aux["gate_probs"]
        self.assertEqual(tuple(gate_probs.shape), (8, 4))
        self.assertTrue(torch.allclose(gate_probs, torch.full_like(gate_probs, 0.25), atol=1e-6))

    def test_surrogate_can_fit_soft_targets(self) -> None:
        rng = np.random.default_rng(3)
        features = rng.normal(size=(256, 6)).astype(np.float32)
        logits = 0.8 * features[:, 0] - 0.5 * features[:, 1] + 0.2 * features[:, 2]
        targets = 1.0 / (1.0 + np.exp(-logits))
        model = SurrogateMLP(input_dim=6, hidden_dim=32)
        artifacts = fit_surrogate(
            model,
            features,
            targets.astype(np.float32),
            epochs=12,
            batch_size=64,
            device=torch.device("cpu"),
            learning_rate=3e-3,
        )
        self.assertLess(float(artifacts.final_loss), 0.68)

    def test_multiscale_surrogate_supports_multihead_margin_fit(self) -> None:
        rng = np.random.default_rng(5)
        features = rng.normal(size=(256, 6)).astype(np.float32)
        base_margin = 0.7 * features[:, 0] - 0.4 * features[:, 1]
        margin_targets = np.stack(
            [
                0.4 * base_margin,
                0.7 * base_margin,
                0.9 * base_margin,
                1.1 * base_margin,
            ],
            axis=1,
        ).astype(np.float32)
        labels = (base_margin > 0.0).astype(np.float32)
        model = SurrogateMLP(input_dim=6, hidden_dim=32, n_hidden_layers=3, output_dim=4)
        artifacts = fit_multiscale_margin_surrogate(
            model,
            features,
            margin_targets,
            labels,
            margin_weights=[0.05, 0.10, 0.15, 0.50],
            bce_weight=0.20,
            epochs=8,
            batch_size=64,
            device=torch.device("cpu"),
            learning_rate=3e-3,
        )
        self.assertLess(float(artifacts.final_loss), 0.8)


@unittest.skipUnless(XGBOOST_AVAILABLE, "xgboost is required for learned_coordinates integration tests")
class XGBoostIntegrationTests(unittest.TestCase):
    def test_metric_pipeline_and_smoke_run(self) -> None:
        from learned_coordinates.eval.metrics import compute_tree_complexity_stats, summarize_model_performance
        from learned_coordinates.models.trainer import fit_learned_transform, fit_xgb_classifier
        from learned_coordinates.models.two_view import fit_two_view_refine_ensemble
        from learned_coordinates.run import run

        bundle = generate_dataset("rotated_sparse_hyperplane", train_size=256, val_size=64, test_size=64, seed=17)
        model = fit_xgb_classifier(
            bundle.train.features,
            bundle.train.labels,
            n_estimators=8,
            max_depth=3,
            seed=17,
            n_jobs=1,
        )
        stats = compute_tree_complexity_stats(model, feature_dim=bundle.input_dim)
        self.assertGreaterEqual(stats["total_leaves"], 1.0)
        summary_row, curve_df = summarize_model_performance(
            model,
            regime="rotated_sparse_hyperplane",
            method="budget_xgb",
            test_features=bundle.test.features,
            test_labels=bundle.test.labels,
            feature_dim=bundle.input_dim,
            target_auc=0.6,
        )
        self.assertIn("test_auc", summary_row)
        self.assertFalse(curve_df.empty)

        learned = fit_learned_transform(
            train_features=bundle.train.features,
            train_labels=bundle.train.labels,
            val_features=bundle.val.features,
            val_labels=bundle.val.labels,
            test_features=bundle.test.features,
            input_dim=bundle.input_dim,
            n_lift=3,
            seed=23,
            tree_budget=8,
            tree_depth=3,
            n_jobs=1,
            alt_epochs=2,
            alt_patience=1,
            surrogate_epochs=2,
            transform_epochs_per_alt=1,
            batch_size=64,
            device="cpu",
            checkpoint_auc_tolerance=1e-3,
            lift_diversity_penalty=1e-3,
            teacher_round_caps=[2, 4],
            checkpoint_metric="val_prefix_auc_area",
        )
        self.assertGreaterEqual(learned.best_epoch, 1)
        self.assertFalse(learned.history.empty)
        self.assertEqual(learned.transformed_test.shape[1], bundle.input_dim + 3)
        self.assertIn("selected_epoch", learned.history.columns)
        self.assertIn("within_auc_tolerance", learned.history.columns)
        self.assertIn("diversity_penalty", learned.history.columns)
        self.assertIn("teacher_tree_budget", learned.history.columns)
        self.assertIn("val_curve_area_full", learned.history.columns)

        learned_multiscale = fit_learned_transform(
            train_features=bundle.train.features,
            train_labels=bundle.train.labels,
            val_features=bundle.val.features,
            val_labels=bundle.val.labels,
            test_features=bundle.test.features,
            input_dim=bundle.input_dim,
            n_lift=3,
            seed=24,
            tree_budget=8,
            tree_depth=3,
            n_jobs=1,
            alt_epochs=2,
            alt_patience=1,
            surrogate_epochs=2,
            transform_epochs_per_alt=1,
            batch_size=64,
            device="cpu",
            transform_mode="numeric_remap",
            numeric_indices=list(range(bundle.input_dim)),
            surrogate_mode="multiscale_margin",
            surrogate_hidden_dim=32,
            surrogate_hidden_layers=3,
            margin_rounds=[2, 4, 8],
            margin_loss_weights=[0.10, 0.20, 0.50],
            margin_bce_weight=0.20,
            checkpoint_metric="val_prefix_auc_area",
            checkpoint_curve_max_leaves=128,
        )
        self.assertGreaterEqual(learned_multiscale.best_epoch, 1)
        self.assertFalse(learned_multiscale.history.empty)
        self.assertEqual(learned_multiscale.transformed_test.shape[1], bundle.input_dim + 3)

        two_view = fit_two_view_refine_ensemble(
            raw_train_features=bundle.train.features,
            raw_val_features=bundle.val.features,
            raw_test_features=bundle.test.features,
            transformed_train_features=learned.transformed_train,
            transformed_val_features=learned.transformed_val,
            transformed_test_features=learned.transformed_test,
            train_labels=bundle.train.labels,
            numeric_indices=list(range(bundle.input_dim)),
            prefix_rounds=3,
            tree_budget=8,
            tree_depth=3,
            seed=29,
            n_jobs=1,
        )
        two_view_summary, two_view_curve = summarize_model_performance(
            two_view.model,
            regime="rotated_sparse_hyperplane",
            method="two_view_refine",
            test_features=two_view.test_view2,
            test_labels=bundle.test.labels,
            feature_dim=two_view.model.feature_dim,
            target_auc=0.6,
        )
        self.assertIn("test_auc", two_view_summary)
        self.assertFalse(two_view_curve.empty)
        self.assertGreater(two_view.model.feature_dim, learned.transformed_test.shape[1])

        with tempfile.TemporaryDirectory() as tmpdir:
            results = run(
                argparse.Namespace(
                    regimes=list(DEFAULT_REGIMES),
                    methods=["raw_xgb", "budget_xgb", "random_rotation", "pca", "learned_transform"],
                    seed=None,
                    seeds=[31, 32],
                    analysis_seed=31,
                    train_size=256,
                    val_size=64,
                    test_size=64,
                    n_features=10,
                    n_lift=3,
                    tree_budget=8,
                    tree_depth=3,
                    raw_estimators=20,
                    raw_depth=4,
                    alt_epochs=2,
                    alt_patience=1,
                    surrogate_epochs=2,
                    transform_epochs_per_alt=1,
                    teacher_round_caps=[2, 4],
                    batch_size=64,
                    lift_diversity_penalty=1e-3,
                    checkpoint_auc_tolerance=1e-3,
                    checkpoint_metric="val_prefix_auc_area",
                    checkpoint_curve_max_leaves=None,
                    device="cpu",
                    n_jobs=1,
                    results_dir=tmpdir,
                )
            )
            self.assertFalse(results["summary_metrics"].empty)
            self.assertFalse(results["summary_metrics_aggregate"].empty)
            self.assertTrue((Path(tmpdir) / "summary_metrics.csv").exists())
            self.assertTrue((Path(tmpdir) / "summary_metrics_aggregate.csv").exists())
            self.assertTrue((Path(tmpdir) / "tradeoff_curves.csv").exists())
            self.assertTrue((Path(tmpdir) / "tradeoff_curves_aggregate.csv").exists())
            self.assertTrue((Path(tmpdir) / "learned_history.csv").exists())
            self.assertTrue((Path(tmpdir) / "learned_history_aggregate.csv").exists())
            self.assertIn("seed", results["summary_metrics"].columns)
            self.assertIn("target_leaves", results["summary_metrics"].columns)
            figures = list((Path(tmpdir) / "figures").glob("*.png"))
            self.assertGreaterEqual(len(figures), 12)


if __name__ == "__main__":
    unittest.main()
