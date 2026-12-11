from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.data_audit import CORE_RATINGS
from analysis.m2_eda import ARTIFACT_NAMES as M2_ARTIFACTS
from analysis.m3_actor_baseline import (
    C_GRID,
    build_logistic_pipeline,
    choose_f1_threshold,
    select_logistic_c,
    validate_actor_primary_rows,
)
from analysis.m4_tree_forest_comparison import (
    MODEL_ORDER,
    build_calibrated_model,
    build_comparison,
    build_tree_estimator,
    candidate_grid,
    grouped_splits,
    select_tree_params,
)
from analysis.interpretation import rating_correlations
from analysis.m5_sensitivity import (
    actor_sensitivity_rows,
    build_couples,
    build_l2_pipeline,
    couple_membership,
    expectation_rows,
    sign_flip_test,
)
from analysis.stretch_gender_split import (
    EXPECTED_PARTICIPANTS,
    EXPECTED_ROWS,
    split_by_gender,
)
from analysis.milestone_common import (
    AUDIT_V5,
    ContractViolation,
    assert_held_out_wave_separation,
    load_analysis_frame,
    refuse_existing_artifacts,
    validate_feature_allowlist,
    validate_pinned_environment,
)


class FeatureContractTests(unittest.TestCase):
    def test_pinned_environment(self) -> None:
        observed = validate_pinned_environment()
        self.assertEqual(observed["python"], "3.14.5")
        self.assertEqual(observed["scikit-learn"], "1.9.1")
        self.assertEqual(observed["matplotlib"], "3.11.2")

    def test_core_allowlist_is_exact(self) -> None:
        self.assertEqual(
            validate_feature_allowlist(
                CORE_RATINGS, "core", audit_dir=AUDIT_V5, require_exact=True
            ),
            CORE_RATINGS,
        )

    def test_prohibited_feature_is_rejected(self) -> None:
        with self.assertRaises(ContractViolation):
            validate_feature_allowlist(
                [*CORE_RATINGS, "match"], "core", audit_dir=AUDIT_V5
            )

    def test_categorical_d_feature_is_rejected(self) -> None:
        with self.assertRaises(ContractViolation):
            validate_feature_allowlist(
                [*CORE_RATINGS, "d_attractive"], "core", audit_dir=AUDIT_V5
            )

    def test_outside_allowlist_feature_is_rejected(self) -> None:
        with self.assertRaises(ContractViolation):
            validate_feature_allowlist(
                [*CORE_RATINGS, "age"], "core", audit_dir=AUDIT_V5
            )

    def test_pipeline_contract(self) -> None:
        pipeline = build_logistic_pipeline(C_GRID[0], CORE_RATINGS)
        self.assertEqual(list(pipeline.named_steps), ["standard_scaler", "logistic_regression"])
        estimator = pipeline.named_steps["logistic_regression"]
        self.assertEqual(estimator.l1_ratio, 0.0)
        self.assertEqual(estimator.solver, "lbfgs")
        self.assertIsNone(estimator.class_weight)


class SplitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = load_analysis_frame()

    def test_actual_outer_waves_are_separated(self) -> None:
        core = validate_actor_primary_rows(self.frame, AUDIT_V5)
        for wave in sorted(core["wave"].unique()):
            assert_held_out_wave_separation(
                core.loc[core["wave"] != wave, "wave"],
                core.loc[core["wave"] == wave, "wave"],
                int(wave),
            )

    def test_held_out_wave_in_training_fails(self) -> None:
        with self.assertRaises(ContractViolation):
            assert_held_out_wave_separation([1, 2, 3], [3], 3)

    def test_wrong_test_wave_fails(self) -> None:
        with self.assertRaises(ContractViolation):
            assert_held_out_wave_separation([1, 2], [3, 4], 3)


class OutputAndMetricContractTests(unittest.TestCase):
    def test_m2_has_six_concepts_and_only_two_variants(self) -> None:
        primary_pngs = [
            name
            for name in M2_ARTIFACTS
            if name.endswith(".png") and "without_wave12" not in name
        ]
        variants = [name for name in M2_ARTIFACTS if name.endswith("without_wave12.png")]
        self.assertEqual(len(primary_pngs), 6)
        self.assertEqual(len(variants), 2)

    def test_existing_artifact_refuses_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            (output / "result.csv").write_text("already here\n")
            with self.assertRaises(FileExistsError):
                refuse_existing_artifacts(output, ["result.csv"], force=False)
            refuse_existing_artifacts(output, ["result.csv"], force=True)

    def test_f1_threshold_prefers_highest_exact_tie(self) -> None:
        y = np.array([1, 0, 1, 0], dtype=int)
        scores = np.array([0.9, 0.8, 0.7, 0.1], dtype=float)
        threshold, best_f1 = choose_f1_threshold(y, scores)
        candidates = []
        for value in np.unique(scores):
            score = float(
                2
                * np.sum((scores >= value) & (y == 1))
                / (
                    2 * np.sum((scores >= value) & (y == 1))
                    + np.sum((scores >= value) & (y == 0))
                    + np.sum((scores < value) & (y == 1))
                )
            )
            if score == best_f1:
                candidates.append(float(value))
        self.assertEqual(threshold, max(candidates))

    def test_logistic_c_prefers_smaller_value_on_exact_tie(self) -> None:
        scores = {0.01: 0.51, 0.1: 0.52, 1.0: 0.53, 10.0: 0.53}
        self.assertEqual(select_logistic_c(scores), 1.0)


class TreeForestContractTests(unittest.TestCase):
    def test_tree_grid_is_frozen(self) -> None:
        grid = candidate_grid("tree")
        self.assertEqual(len(grid), 9)
        self.assertEqual({p["max_depth"] for p in grid}, {2, 3, 4})
        self.assertEqual({p["min_samples_leaf"] for p in grid}, {10, 25, 50})

    def test_forest_grid_is_frozen(self) -> None:
        grid = candidate_grid("forest")
        self.assertEqual(len(grid), 6)
        self.assertEqual({p["max_depth"] for p in grid}, {3, 5})
        self.assertEqual({p["min_samples_leaf"] for p in grid}, {5, 10, 25})

    def test_grid_order_is_charter_tie_preference(self) -> None:
        self.assertEqual(
            [(p["max_depth"], p["min_samples_leaf"]) for p in candidate_grid("tree")[:4]],
            [(2, 50), (2, 25), (2, 10), (3, 50)],
        )

    def test_tie_prefers_shallower_then_larger_leaf(self) -> None:
        scored = [
            ({"max_depth": 4, "min_samples_leaf": 50}, 0.55),
            ({"max_depth": 3, "min_samples_leaf": 10}, 0.55),
            ({"max_depth": 3, "min_samples_leaf": 25}, 0.55),
            ({"max_depth": 2, "min_samples_leaf": 50}, 0.54),
        ]
        self.assertEqual(
            select_tree_params(scored), {"max_depth": 3, "min_samples_leaf": 25}
        )

    def test_strictly_better_score_wins(self) -> None:
        scored = [
            ({"max_depth": 2, "min_samples_leaf": 50}, 0.54),
            ({"max_depth": 4, "min_samples_leaf": 10}, 0.56),
        ]
        self.assertEqual(
            select_tree_params(scored), {"max_depth": 4, "min_samples_leaf": 10}
        )

    def test_tree_estimator_contract(self) -> None:
        tree = build_tree_estimator(
            "tree", {"max_depth": 3, "min_samples_leaf": 25}, CORE_RATINGS
        )
        self.assertIsNone(tree.class_weight)
        self.assertEqual(tree.random_state, 4622)
        self.assertFalse(hasattr(tree, "named_steps"))  # unscaled: no pipeline

    def test_forest_estimator_contract(self) -> None:
        forest = build_tree_estimator(
            "forest", {"max_depth": 5, "min_samples_leaf": 10}, CORE_RATINGS
        )
        self.assertEqual(forest.n_estimators, 500)
        self.assertEqual(forest.max_features, "sqrt")
        self.assertEqual(forest.random_state, 4622)
        self.assertIsNone(forest.class_weight)

    def test_off_grid_parameters_are_rejected(self) -> None:
        with self.assertRaises(ContractViolation):
            build_tree_estimator(
                "forest", {"max_depth": 4, "min_samples_leaf": 10}, CORE_RATINGS
            )
        with self.assertRaises(ContractViolation):
            build_tree_estimator(
                "tree", {"max_depth": 3, "min_samples_leaf": 25}, [*CORE_RATINGS, "age"]
            )

    def test_grouped_splits_keep_waves_together(self) -> None:
        waves = np.repeat(np.arange(1, 17), 3)
        splits = grouped_splits(waves, 5)
        self.assertEqual(len(splits), 5)
        for fit, held in splits:
            self.assertFalse(set(waves[fit]) & set(waves[held]))

    def test_calibration_is_grouped_sigmoid_ensemble(self) -> None:
        waves = np.repeat(np.arange(1, 17), 3)
        calibrated, splits = build_calibrated_model(
            "tree", {"max_depth": 2, "min_samples_leaf": 50}, CORE_RATINGS, waves
        )
        self.assertEqual(calibrated.method, "sigmoid")
        self.assertIs(calibrated.ensemble, True)
        self.assertIs(calibrated.cv, splits)

    def test_comparison_rebuilds_from_saved_predictions(self) -> None:
        rng = np.random.default_rng(1)
        rows = []
        for wave in range(1, 22):
            for person in range(20):
                rows.append(
                    {
                        "row_index": len(rows),
                        "wave": wave,
                        "participant_id": f"P{wave:02d}{person:02d}",
                        "actor_fold": person % 5,
                        "match": int(person % 4 == 0),
                        "outer_training_prevalence": 0.25,
                    }
                )
        base = pd.DataFrame(rows)
        with tempfile.TemporaryDirectory() as temporary:
            paths = {}
            for model in MODEL_ORDER:
                frame = base.copy()
                frame["score"] = rng.uniform(0.05, 0.6, size=len(frame))
                frame["predicted_label"] = (frame["score"] >= 0.3).astype(int)
                paths[model] = Path(temporary) / f"{model}.csv"
                frame.to_csv(paths[model], index=False)
            by_wave, table, draws, _ = build_comparison(paths)
        self.assertEqual(len(by_wave), 63)
        self.assertEqual(list(table["model"]), list(MODEL_ORDER))
        self.assertTrue(np.isnan(table.loc[0, "difference_vs_logistic_roc_auc"]))
        self.assertEqual(len(draws), 10_000)
        tree = table.set_index("model").loc["tree"]
        expected = (
            by_wave[by_wave["model"] == "tree"]["roc_auc"].to_numpy()
            - by_wave[by_wave["model"] == "logistic"]["roc_auc"].to_numpy()
        ).mean()
        self.assertAlmostEqual(tree["difference_vs_logistic_roc_auc"], expected, places=12)

    def test_comparison_rejects_mismatched_rows(self) -> None:
        frame = pd.DataFrame(
            {
                "row_index": [0, 1],
                "wave": [1, 1],
                "participant_id": ["P1", "P2"],
                "actor_fold": [0, 1],
                "match": [0, 1],
                "score": [0.1, 0.2],
                "predicted_label": [0, 1],
                "outer_training_prevalence": [0.2, 0.2],
            }
        )
        with tempfile.TemporaryDirectory() as temporary:
            paths = {}
            for model in MODEL_ORDER:
                copy = frame.copy()
                if model == "forest":
                    copy["match"] = [1, 0]
                paths[model] = Path(temporary) / f"{model}.csv"
                copy.to_csv(paths[model], index=False)
            with self.assertRaises(ContractViolation):
                build_comparison(paths)


class GenderSplitContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.core = validate_actor_primary_rows(load_analysis_frame(), AUDIT_V5)

    def test_split_counts_and_partition(self) -> None:
        parts = split_by_gender(self.core)
        self.assertEqual({g: len(p) for g, p in parts.items()}, EXPECTED_ROWS)
        self.assertEqual(
            {g: p["participant_id"].nunique() for g, p in parts.items()},
            EXPECTED_PARTICIPANTS,
        )
        combined = pd.concat(parts.values())["row_index"]
        self.assertEqual(sorted(combined), sorted(self.core["row_index"]))

    def test_every_wave_has_both_classes_per_gender(self) -> None:
        for part in split_by_gender(self.core).values():
            self.assertEqual(part["wave"].nunique(), 21)
            self.assertTrue((part.groupby("wave")["match"].nunique() == 2).all())

    def test_unexpected_gender_level_is_rejected(self) -> None:
        broken = self.core.copy()
        broken.loc[broken.index[:15], "gender"] = "?"
        with self.assertRaises(ContractViolation):
            split_by_gender(broken)


class SensitivityContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame = load_analysis_frame()
        cls.core = validate_actor_primary_rows(cls.frame, AUDIT_V5)

    def test_sensitivity_row_sets(self) -> None:
        rows = actor_sensitivity_rows(self.frame, self.core, AUDIT_V5)
        self.assertEqual(len(rows["core_imputation"]), 8_378)
        self.assertEqual(rows["core_imputation"]["participant_id"].nunique(), 551)
        self.assertEqual(int(rows["core_imputation"]["core_profile_missing"].sum()), 105)
        self.assertEqual(len(rows["without_one_sided"]), 8_263)
        self.assertNotIn(12, set(rows["without_wave_12"]["wave"]))
        self.assertEqual(rows["without_wave_12"]["wave"].nunique(), 20)

    def test_expectation_subset_is_identical_1800_rows(self) -> None:
        rows = expectation_rows(self.frame, AUDIT_V5)
        self.assertEqual(len(rows), 1_800)
        self.assertEqual(sorted(rows["wave"].unique()), [1, 2, 3, 4, 5])

    def test_couples_are_gender_ordered(self) -> None:
        couples = build_couples(self.frame, AUDIT_V5)
        self.assertEqual(len(couples), 4_184)
        self.assertEqual(int(couples["core_complete"].sum()), 4_079)
        ratings = self.frame.set_index("participant_id")
        first = couples.iloc[0]
        self.assertEqual(
            first["woman_attractive"],
            ratings.loc[first["participant_a"], "attractive"].iloc[0],
        )

    def test_couple_membership_rule(self) -> None:
        fold_a = np.array([0, 0, 1, 2, 1])
        fold_b = np.array([0, 1, 1, 3, 0])
        self.assertEqual(
            list(couple_membership(fold_a, fold_b, 0)),
            ["test", "dropped", "train", "train", "dropped"],
        )

    def test_sign_flip_all_positive_hits_minimum_p(self) -> None:
        p_value, patterns = sign_flip_test(np.array([0.01, 0.02, 0.03, 0.04, 0.05]))
        self.assertEqual(len(patterns), 32)
        self.assertEqual(p_value, 1 / 32)

    def test_sign_flip_counts_patterns_at_least_observed(self) -> None:
        differences = np.array([0.03, -0.01, 0.02, 0.0, 0.01])
        p_value, _ = sign_flip_test(differences)
        observed = differences.mean()
        expected = sum(
            np.mean(np.array(signs) * differences) >= observed - 1e-15
            for signs in np.array(np.meshgrid(*[[1, -1]] * 5)).T.reshape(-1, 5)
        ) / 32
        self.assertEqual(p_value, expected)

    def test_l2_pipeline_imputes_only_when_requested(self) -> None:
        plain = build_l2_pipeline(0.1, CORE_RATINGS, "core")
        self.assertEqual(list(plain.named_steps), ["standard_scaler", "logistic_regression"])
        imputed = build_l2_pipeline(
            0.1, [*CORE_RATINGS, "core_profile_missing"], "core_imputation_sensitivity", impute=True
        )
        self.assertEqual(imputed.steps[0][0], "median_imputer")
        self.assertIsNone(imputed.named_steps["logistic_regression"].class_weight)

    def test_l2_pipeline_rejects_leaking_feature(self) -> None:
        with self.assertRaises(ContractViolation):
            build_l2_pipeline(0.1, [*CORE_RATINGS, "expected_num_matches"], "core")
        with self.assertRaises(ContractViolation):
            build_l2_pipeline(0.5, CORE_RATINGS, "core")

    def test_trait_correlations_are_participant_level(self) -> None:
        table = rating_correlations(self.core)
        self.assertEqual(len(table), 20)
        self.assertTrue((table["participants"] == 542).all())


if __name__ == "__main__":
    unittest.main()
