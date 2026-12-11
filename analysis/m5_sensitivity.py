"""Milestone 5: the charter's sensitivity analyses, each labeled as its own estimand.

Charter Version 5.2, Milestone 5 ("Participant sensitivities, actor-grouped
logistic evaluation, couple logistic benchmark, early-wave expectation
analysis, and scoped wave 12 exclusion"). Every model is the L2 logistic
pipeline with the frozen C grid (0.01, 0.1, 1, 10), no class weights, and the
smaller C winning exact ties.

1. core_imputation: all 8,378 rows / 551 participants; median-impute the five
   ratings from training-fold rows (inside every fit) and add
   core_profile_missing. Actor LOWO metrics plus the 551-participant metrics.
2. without_one_sided: actor primary (with average precision and probability
   metrics) and participant metrics rerun without the ten one-sided rows.
3. without_wave_12: actor primary, actor average precision, and participant
   primary and secondary metrics rerun without wave 12 (20 waves).
4. new_actor: five exported actor folds; inner tuning leaves out each of the
   four remaining actor folds; pooled out-of-fold ROC AUC minus 0.5; 10,000
   resamples of participants within each wave (default_rng(4623)).
5. couple: gender-ordered couple features (woman's five ratings then man's
   five) on 4,079 complete-core pairs; outer fold k trains on couples with both
   people outside k and tests on couples with both people in k; inner fold j
   repeats the rule outside k and j; tuned on pooled inner-validation ROC AUC.
   Pooled ROC AUC minus 0.5 over the 825 pure test couples; 2,000 within-wave
   pair-score permutations (default_rng(4624)); 10,000 wave-clustered test-couple
   resamples (default_rng(4623)). The 105-pair imputation sensitivity uses all
   4,184 pairs, training-couple medians for each gendered column, and the two
   gendered missing-profile indicators.
6. expectation: waves 1-5, the identical 1,800 complete rows (including all ten
   one-sided rows); core versus core plus expected_num_interested_in_me; outer
   and inner leave-one-wave-out; five per-wave ROC AUC differences and the
   one-sided exact 32-pattern sign-flip p-value. No bootstrap.

The new-actor, couple, expectation, and Milestone 4 analyses are not rerun
without the one-sided rows, and the wave-12 exclusion applies only to item 3.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_audit import CORE_RATINGS, EXPECTED_COMPLETE_CORE_COUPLE_MEMBERSHIP
from .m3_actor_baseline import (
    C_GRID,
    PERMUTATION_REPETITIONS,
    PERMUTATION_SEED,
    RESAMPLING_REPETITIONS,
    RESAMPLING_SEED,
    actor_average_precision_permutation,
    build_participant_results,
    choose_f1_threshold,
    select_logistic_c,
    validate_actor_primary_rows,
)
from .milestone_common import (
    AUDIT_V5,
    RAW_DATA,
    ROOT,
    ContractViolation,
    assert_held_out_wave_separation,
    commit_staged_artifacts,
    frozen_input_hashes,
    load_analysis_frame,
    load_feature_policy,
    refuse_existing_artifacts,
    validate_feature_allowlist,
    validate_pinned_environment,
    write_json,
)


M5_OUTPUT = ROOT / "output" / "m5"
EXPECTATION = "expected_num_interested_in_me"
WAVE_12 = 12

ARTIFACT_NAMES = [
    "actor_sensitivity_predictions.csv",
    "actor_sensitivity_metrics_by_wave.csv",
    "actor_sensitivity_tuning.csv",
    "participant_sensitivity_predictions.csv",
    "participant_sensitivity_metrics_by_wave.csv",
    "sensitivity_intervals.csv",
    "new_actor_predictions.csv",
    "new_actor_tuning.csv",
    "couple_predictions.csv",
    "couple_tuning.csv",
    "couple_membership_check.csv",
    "expectation_predictions.csv",
    "expectation_by_wave.csv",
    "expectation_sign_flip_patterns.csv",
    "m5_summary.json",
    "m5_manifest.json",
]


# ---------------------------------------------------------------------------
# Shared estimator and tuning
# ---------------------------------------------------------------------------


def build_l2_pipeline(
    c_value: float,
    features: Sequence[str],
    allowlist: str,
    *,
    impute: bool = False,
    audit_dir: Path = AUDIT_V5,
) -> Pipeline:
    """The charter's L2 logistic pipeline for any frozen allowlist.

    With impute=True a median imputer is fitted inside the same training fit,
    so medians always come from training rows only.
    """
    validate_feature_allowlist(features, allowlist, audit_dir=audit_dir, require_exact=True)
    if float(c_value) not in C_GRID:
        raise ContractViolation(f"C must be in the frozen grid {C_GRID}: {c_value}")
    steps: list[tuple[str, Any]] = []
    if impute:
        steps.append(("median_imputer", SimpleImputer(strategy="median")))
    steps += [
        ("standard_scaler", StandardScaler()),
        (
            "logistic_regression",
            LogisticRegression(
                C=float(c_value),
                l1_ratio=0.0,
                solver="lbfgs",
                class_weight=None,
                max_iter=2_000,
            ),
        ),
    ]
    return Pipeline(steps)


def allowlist_features(allowlist: str, audit_dir: Path) -> list[str]:
    return list(load_feature_policy(audit_dir)["feature_allowlists"][allowlist])


def mean_wave_auc(y: np.ndarray, scores: np.ndarray, waves: np.ndarray) -> tuple[float, int]:
    """Unweighted mean per-wave ROC AUC; waves lacking a class are skipped and counted."""
    values, skipped = [], 0
    for wave in np.unique(waves):
        mask = waves == wave
        if np.unique(y[mask]).size != 2:
            skipped += 1
            continue
        values.append(float(roc_auc_score(y[mask], scores[mask])))
    if not values:
        raise ContractViolation("no inner wave has both outcome classes")
    return float(np.mean(values)), skipped


# ---------------------------------------------------------------------------
# Generic actor LOWO (items 1-3 and the expectation subset)
# ---------------------------------------------------------------------------


def run_actor_lowo(
    rows: pd.DataFrame,
    features: Sequence[str],
    allowlist: str,
    analysis: str,
    *,
    impute: bool,
    inner: str,
    audit_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """LOWO with inner C tuning, mirroring the Milestone 3 primary."""
    rows = rows.sort_values("row_index").reset_index(drop=True)
    features = list(features)
    waves = sorted(int(w) for w in rows["wave"].unique())
    parts, metrics, tuning = [], [], []
    for outer_wave in waves:
        train = rows[rows["wave"] != outer_wave].reset_index(drop=True)
        test = rows[rows["wave"] == outer_wave].reset_index(drop=True)
        assert_held_out_wave_separation(train["wave"], test["wave"], outer_wave)
        x, y = train[features], train["match"].to_numpy(dtype=int)
        groups = train["wave"].to_numpy(dtype=int)
        if inner == "group_kfold":
            splitter: Any = GroupKFold(n_splits=5, shuffle=False)
        elif inner == "leave_one_wave_out":
            splitter = LeaveOneGroupOut()
        else:
            raise ContractViolation(f"unknown inner splitter {inner}")
        splits = list(splitter.split(x, y, groups=groups))

        scores_by_c, oof_by_c = {}, {}
        for c_value in C_GRID:
            oof = np.full(len(train), np.nan)
            for fit, held in splits:
                if set(groups[fit]) & set(groups[held]) or outer_wave in groups[fit]:
                    raise ContractViolation("inner split leaks a wave")
                model = build_l2_pipeline(c_value, features, allowlist, impute=impute, audit_dir=audit_dir)
                model.fit(x.iloc[fit], y[fit])
                oof[held] = model.predict_proba(x.iloc[held])[:, 1]
            if np.isnan(oof).any():
                raise ContractViolation("inner OOF predictions incomplete")
            score, skipped = mean_wave_auc(y, oof, groups)
            scores_by_c[float(c_value)] = score
            oof_by_c[float(c_value)] = oof
            tuning.append(
                {
                    "analysis": analysis,
                    "outer_wave": outer_wave,
                    "c": float(c_value),
                    "mean_inner_wave_roc_auc": score,
                    "inner_waves_skipped_single_class": skipped,
                }
            )
        selected = select_logistic_c(scores_by_c)
        for record in tuning[-len(C_GRID):]:
            record["selected"] = record["c"] == selected
        threshold, _ = choose_f1_threshold(y, oof_by_c[selected])

        model = build_l2_pipeline(selected, features, allowlist, impute=impute, audit_dir=audit_dir)
        model.fit(x, y)
        scores = model.predict_proba(test[features])[:, 1]
        labels = (scores >= threshold).astype(int)
        prevalence = float(y.mean())
        y_test = test["match"].to_numpy(dtype=int)
        baseline = np.full(len(test), prevalence)

        part = test[["row_index", "wave", "participant_id", "match"]].copy()
        part["analysis"] = analysis
        part["selected_c"] = selected
        part["f1_threshold"] = threshold
        part["score"] = scores
        part["predicted_label"] = labels
        part["outer_training_prevalence"] = prevalence
        parts.append(part)
        auc = float(roc_auc_score(y_test, scores))
        metrics.append(
            {
                "analysis": analysis,
                "wave": outer_wave,
                "test_rows": int(len(test)),
                "positive_rows": int(y_test.sum()),
                "selected_c": selected,
                "roc_auc": auc,
                "roc_auc_minus_0_5": auc - 0.5,
                "average_precision": float(average_precision_score(y_test, scores)),
                "log_loss": float(log_loss(y_test, scores, labels=[0, 1])),
                "brier_score": float(brier_score_loss(y_test, scores)),
                "training_prevalence_log_loss": float(log_loss(y_test, baseline, labels=[0, 1])),
                "training_prevalence_brier_score": float(brier_score_loss(y_test, baseline)),
                "model_f1": float(f1_score(y_test, labels, zero_division=0)),
                "all_positive_f1": float(f1_score(y_test, np.ones(len(test), dtype=int), zero_division=0)),
            }
        )
    predictions = pd.concat(parts, ignore_index=True).sort_values("row_index").reset_index(drop=True)
    if len(predictions) != len(rows) or predictions["row_index"].duplicated().any():
        raise ContractViolation(f"{analysis}: every row needs exactly one outer prediction")
    return predictions, pd.DataFrame.from_records(metrics), tuning


def whole_wave_intervals(
    analysis: str,
    actor_by_wave: pd.DataFrame,
    participant: pd.DataFrame,
    participant_by_wave: pd.DataFrame,
) -> list[dict[str, Any]]:
    """The Milestone 3 whole-wave resampling, for any number of waves."""
    waves = np.sort(actor_by_wave["wave"].to_numpy(dtype=int))
    rng = np.random.default_rng(RESAMPLING_SEED)
    sampled = rng.integers(0, len(waves), size=(RESAMPLING_REPETITIONS, len(waves)))
    actor = actor_by_wave.set_index("wave").reindex(waves)["roc_auc_minus_0_5"].to_numpy()
    spearman = participant_by_wave.set_index("wave").reindex(waves)["spearman_correlation"].to_numpy()
    grouped = participant.groupby("wave").agg(
        n=("participant_id", "size"),
        brier=("brier_improvement", "sum"),
        deviance=("deviance_improvement", "sum"),
    ).reindex(waves)
    draws = {
        "actor_mean_wave_roc_auc_minus_0_5": (actor[sampled].mean(axis=1), float(actor.mean())),
        "participant_mean_wave_spearman": (
            np.nanmean(spearman[sampled], axis=1),
            float(np.nanmean(spearman)),
        ),
        "participant_equal_weight_brier_improvement": (
            grouped["brier"].to_numpy()[sampled].sum(axis=1) / grouped["n"].to_numpy()[sampled].sum(axis=1),
            float(participant["brier_improvement"].mean()),
        ),
        "participant_sum_deviance_improvement": (
            grouped["deviance"].to_numpy()[sampled].sum(axis=1),
            float(participant["deviance_improvement"].sum()),
        ),
    }
    records = []
    for metric, (values, estimate) in draws.items():
        lower, upper = np.percentile(values, [2.5, 97.5])
        records.append(
            {
                "analysis": analysis,
                "metric": metric,
                "estimate": estimate,
                "lower_95_percentile": float(lower),
                "upper_95_percentile": float(upper),
                "resamples": RESAMPLING_REPETITIONS,
                "seed": RESAMPLING_SEED,
                "cluster": "whole wave",
                "waves": int(len(waves)),
            }
        )
    return records


def actor_sensitivity_rows(frame: pd.DataFrame, core: pd.DataFrame, audit_dir: Path) -> dict[str, pd.DataFrame]:
    """Row sets for the three actor/participant sensitivities, with asserted counts."""
    everyone = frame.sort_values("row_index").reset_index(drop=True).copy()
    everyone["core_profile_missing"] = everyone["core_rating_missing"].astype(int)
    missing_together = everyone[CORE_RATINGS].isna().all(axis=1) == everyone["core_rating_missing"]
    if not missing_together.all():
        raise ContractViolation("core ratings must be missing together for core_profile_missing")
    if len(everyone) != 8_378 or everyone["participant_id"].nunique() != 551:
        raise ContractViolation("imputation sensitivity must cover 8,378 rows and 551 participants")

    one_sided = set(pd.read_csv(audit_dir / "one_sided_rows.csv")["row_index"].astype(int))
    without_one_sided = core[~core["row_index"].isin(one_sided)].reset_index(drop=True)
    if len(without_one_sided) != len(core) - 10:
        raise ContractViolation("exactly ten one-sided rows must be removed")
    without_wave_12 = core[core["wave"] != WAVE_12].reset_index(drop=True)
    if without_wave_12["wave"].nunique() != 20:
        raise ContractViolation("the wave-12 exclusion must leave 20 waves")
    return {
        "core_imputation": everyone,
        "without_one_sided": without_one_sided,
        "without_wave_12": without_wave_12,
    }


# ---------------------------------------------------------------------------
# Item 4: new actor
# ---------------------------------------------------------------------------


def run_new_actor(core: pd.DataFrame, audit_dir: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    features = list(CORE_RATINGS)
    core = core.sort_values("row_index").reset_index(drop=True)
    folds = sorted(int(f) for f in core["actor_fold"].unique())
    if folds != [0, 1, 2, 3, 4]:
        raise ContractViolation(f"actor folds must be 0-4: {folds}")
    parts, tuning = [], []
    for k in folds:
        train = core[core["actor_fold"] != k].reset_index(drop=True)
        test = core[core["actor_fold"] == k].reset_index(drop=True)
        if set(train["participant_id"]) & set(test["participant_id"]):
            raise ContractViolation("an actor crosses train and test")
        y = train["match"].to_numpy(dtype=int)
        waves = train["wave"].to_numpy(dtype=int)
        scores_by_c = {}
        for c_value in C_GRID:
            oof = np.full(len(train), np.nan)
            for j in (f for f in folds if f != k):
                held = (train["actor_fold"] == j).to_numpy()
                model = build_l2_pipeline(c_value, features, "core", audit_dir=audit_dir)
                model.fit(train.loc[~held, features], y[~held])
                oof[held] = model.predict_proba(train.loc[held, features])[:, 1]
            score, skipped = mean_wave_auc(y, oof, waves)
            scores_by_c[float(c_value)] = score
            tuning.append(
                {
                    "outer_actor_fold": k,
                    "c": float(c_value),
                    "mean_inner_wave_roc_auc": score,
                    "inner_waves_skipped_single_class": skipped,
                }
            )
        selected = select_logistic_c(scores_by_c)
        for record in tuning[-len(C_GRID):]:
            record["selected"] = record["c"] == selected
        model = build_l2_pipeline(selected, features, "core", audit_dir=audit_dir)
        model.fit(train[features], y)
        part = test[["row_index", "wave", "participant_id", "actor_fold", "match"]].copy()
        part["selected_c"] = selected
        part["score"] = model.predict_proba(test[features])[:, 1]
        parts.append(part)
    predictions = pd.concat(parts, ignore_index=True).sort_values("row_index").reset_index(drop=True)
    if len(predictions) != len(core):
        raise ContractViolation("new-actor predictions must cover every complete-core row")
    return predictions, tuning


def new_actor_interval(predictions: pd.DataFrame) -> dict[str, Any]:
    """Resample participants within each wave; weights carry the multiplicities."""
    y = predictions["match"].to_numpy(dtype=int)
    scores = predictions["score"].to_numpy(dtype=float)
    codes, participants = pd.factorize(predictions["participant_id"], sort=True)
    wave_of = predictions.groupby("participant_id")["wave"].first().reindex(participants).to_numpy()
    by_wave = [np.flatnonzero(wave_of == wave) for wave in np.unique(wave_of)]
    rng = np.random.default_rng(RESAMPLING_SEED)
    draws = np.empty(RESAMPLING_REPETITIONS)
    for replicate in range(RESAMPLING_REPETITIONS):
        multiplicity = np.zeros(len(participants))
        for members in by_wave:
            chosen = rng.integers(0, len(members), size=len(members))
            np.add.at(multiplicity, members[chosen], 1)
        weights = multiplicity[codes]
        keep = weights > 0
        draws[replicate] = roc_auc_score(y[keep], scores[keep], sample_weight=weights[keep]) - 0.5
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {
        "pooled_oof_roc_auc_minus_0_5": float(roc_auc_score(y, scores) - 0.5),
        "lower_95_percentile": float(lower),
        "upper_95_percentile": float(upper),
        "resamples": RESAMPLING_REPETITIONS,
        "seed": RESAMPLING_SEED,
        "cluster": "participants resampled within each wave",
    }


# ---------------------------------------------------------------------------
# Item 5: couple benchmark
# ---------------------------------------------------------------------------


def build_couples(frame: pd.DataFrame, audit_dir: Path) -> pd.DataFrame:
    """One gender-ordered row per reciprocal pair: woman's five ratings, then man's."""
    pairs = pd.read_csv(audit_dir / "reciprocal_pairs.csv")
    if len(pairs) != 4_184:
        raise ContractViolation("expected 4,184 reciprocal pairs")
    if not ((pairs["gender_a"] == "female") & (pairs["gender_b"] == "male")).all():
        raise ContractViolation("reciprocal pairs must list the woman as person a")
    ratings = frame.set_index("row_index")[CORE_RATINGS]
    woman = ratings.loc[pairs["row_a"].to_numpy()].to_numpy()
    man = ratings.loc[pairs["row_b"].to_numpy()].to_numpy()
    couples = pairs[["pair_id", "wave", "participant_a", "participant_b", "fold_a", "fold_b", "match", "core_complete"]].copy()
    for index, rating in enumerate(CORE_RATINGS):
        couples[f"woman_{rating}"] = woman[:, index]
        couples[f"man_{rating}"] = man[:, index]
    couples["woman_core_profile_missing"] = np.isnan(woman).any(axis=1).astype(int)
    couples["man_core_profile_missing"] = np.isnan(man).any(axis=1).astype(int)
    complete = (couples["woman_core_profile_missing"] == 0) & (couples["man_core_profile_missing"] == 0)
    if not complete.equals(couples["core_complete"].astype(bool)):
        raise ContractViolation("core_complete disagrees with the couple ratings")
    if int(complete.sum()) != 4_079 or int(couples.loc[~complete, "match"].sum()) != 29:
        raise ContractViolation("expected 4,079 complete-core pairs and 29 matches among the other 105")
    return couples


def couple_membership(fold_a: np.ndarray, fold_b: np.ndarray, k: int) -> np.ndarray:
    """train / test / dropped for outer fold k (charter two-person rule)."""
    in_a, in_b = fold_a == k, fold_b == k
    return np.where(~in_a & ~in_b, "train", np.where(in_a & in_b, "test", "dropped"))


def run_couple(
    couples: pd.DataFrame,
    allowlist: str,
    analysis: str,
    *,
    impute: bool,
    expected_membership: dict[int, dict[str, int]],
    audit_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    features = allowlist_features(allowlist, audit_dir)
    couples = couples.reset_index(drop=True)
    fold_a = couples["fold_a"].to_numpy(dtype=int)
    fold_b = couples["fold_b"].to_numpy(dtype=int)
    y_all = couples["match"].to_numpy(dtype=int)
    parts, tuning, membership_records = [], [], []
    for k in range(5):
        role = couple_membership(fold_a, fold_b, k)
        counts = {name: int((role == name).sum()) for name in ("train", "test", "dropped")}
        if counts != expected_membership[k]:
            raise ContractViolation(f"{analysis} fold {k} membership {counts} != {expected_membership[k]}")
        membership_records.append({"analysis": analysis, "outer_fold": k, **counts})
        train_index = np.flatnonzero(role == "train")
        scores_by_c = {}
        for c_value in C_GRID:
            validation_y, validation_scores = [], []
            for j in (f for f in range(5) if f != k):
                inner_train = train_index[(fold_a[train_index] != j) & (fold_b[train_index] != j)]
                inner_val = train_index[(fold_a[train_index] == j) & (fold_b[train_index] == j)]
                model = build_l2_pipeline(c_value, features, allowlist, impute=impute, audit_dir=audit_dir)
                model.fit(couples.loc[inner_train, features], y_all[inner_train])
                validation_scores.append(model.predict_proba(couples.loc[inner_val, features])[:, 1])
                validation_y.append(y_all[inner_val])
            pooled = float(roc_auc_score(np.concatenate(validation_y), np.concatenate(validation_scores)))
            scores_by_c[float(c_value)] = pooled
            tuning.append({"analysis": analysis, "outer_fold": k, "c": float(c_value), "pooled_inner_roc_auc": pooled})
        selected = select_logistic_c(scores_by_c)
        for record in tuning[-len(C_GRID):]:
            record["selected"] = record["c"] == selected
        model = build_l2_pipeline(selected, features, allowlist, impute=impute, audit_dir=audit_dir)
        model.fit(couples.loc[train_index, features], y_all[train_index])
        test_index = np.flatnonzero(role == "test")
        part = couples.loc[test_index, ["pair_id", "wave", "match", "core_complete"]].copy()
        part["analysis"] = analysis
        part["outer_fold"] = k
        part["selected_c"] = selected
        part["score"] = model.predict_proba(couples.loc[test_index, features])[:, 1]
        parts.append(part)
    return pd.concat(parts, ignore_index=True), tuning, membership_records


def couple_inference(predictions: pd.DataFrame) -> dict[str, Any]:
    y = predictions["match"].to_numpy(dtype=int)
    scores = predictions["score"].to_numpy(dtype=float)
    waves = predictions["wave"].to_numpy(dtype=int)
    observed = float(roc_auc_score(y, scores))

    permutation_rng = np.random.default_rng(PERMUTATION_SEED)
    wave_members = [np.flatnonzero(waves == wave) for wave in np.unique(waves)]
    null = np.empty(PERMUTATION_REPETITIONS)
    for replicate in range(PERMUTATION_REPETITIONS):
        permuted = scores.copy()
        for members in wave_members:
            permuted[members] = scores[permutation_rng.permutation(members)]
        null[replicate] = roc_auc_score(y, permuted)
    exceed = int(np.count_nonzero(null >= observed))

    resampling_rng = np.random.default_rng(RESAMPLING_SEED)
    unique_waves = np.unique(waves)
    wave_codes = np.searchsorted(unique_waves, waves)
    draws = np.empty(RESAMPLING_REPETITIONS)
    for replicate in range(RESAMPLING_REPETITIONS):
        chosen = resampling_rng.integers(0, len(unique_waves), size=len(unique_waves))
        weights = np.bincount(chosen, minlength=len(unique_waves))[wave_codes].astype(float)
        keep = weights > 0
        if np.unique(y[keep]).size != 2:
            raise ContractViolation("a couple resample lacks both classes")
        draws[replicate] = roc_auc_score(y[keep], scores[keep], sample_weight=weights[keep]) - 0.5
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return {
        "test_couples": int(len(y)),
        "test_matches": int(y.sum()),
        "pooled_roc_auc_minus_0_5": observed - 0.5,
        "permutation_null_mean_roc_auc": float(null.mean()),
        "permutation_null_at_least_observed": exceed,
        "permutation_p_value": float((1 + exceed) / (PERMUTATION_REPETITIONS + 1)),
        "permutations": PERMUTATION_REPETITIONS,
        "permutation_seed": PERMUTATION_SEED,
        "permutation_rule": "pair scores shuffled among test couples within each wave",
        "lower_95_percentile": float(lower),
        "upper_95_percentile": float(upper),
        "resamples": RESAMPLING_REPETITIONS,
        "resampling_seed": RESAMPLING_SEED,
        "resampling_cluster": "whole waves of test couples",
    }


# ---------------------------------------------------------------------------
# Item 6: early-wave expectation
# ---------------------------------------------------------------------------


def expectation_rows(frame: pd.DataFrame, audit_dir: Path) -> pd.DataFrame:
    rows = frame[
        (frame["wave"] <= 5) & ~frame["core_rating_missing"] & frame[EXPECTATION].notna()
    ].copy()
    one_sided = set(pd.read_csv(audit_dir / "one_sided_rows.csv")["row_index"].astype(int))
    if len(rows) != 1_800 or sorted(rows["wave"].unique()) != [1, 2, 3, 4, 5]:
        raise ContractViolation(f"expectation subset must be 1,800 rows in waves 1-5; got {len(rows)}")
    if not one_sided <= set(rows["row_index"]):
        raise ContractViolation("all ten one-sided rows must be in the expectation subset")
    return rows.sort_values("row_index").reset_index(drop=True)


def sign_flip_test(differences: np.ndarray) -> tuple[float, pd.DataFrame]:
    """One-sided exact test over all 2^5 sign patterns, observed pattern included."""
    observed = float(np.mean(differences))
    records = []
    for signs in itertools.product((1, -1), repeat=len(differences)):
        mean = float(np.mean(np.asarray(signs) * differences))
        records.append(
            {
                "signs": " ".join("+" if s > 0 else "-" for s in signs),
                "mean_difference": mean,
                "at_least_observed": bool(mean >= observed - 1e-15),
            }
        )
    patterns = pd.DataFrame.from_records(records)
    return float(patterns["at_least_observed"].sum() / len(patterns)), patterns


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build_milestone_5(
    *,
    input_path: Path = RAW_DATA,
    audit_dir: Path = AUDIT_V5,
    output_dir: Path = M5_OUTPUT,
    force: bool = False,
) -> list[Path]:
    environment = validate_pinned_environment()
    refuse_existing_artifacts(output_dir, ARTIFACT_NAMES, force)
    frame = load_analysis_frame(input_path, audit_dir)
    core = validate_actor_primary_rows(frame, audit_dir)
    summary: dict[str, Any] = {"milestone": 5}

    # Items 1-3: actor and participant sensitivities.
    row_sets = actor_sensitivity_rows(frame, core, audit_dir)
    settings = {
        "core_imputation": ("core_imputation_sensitivity", True),
        "without_one_sided": ("core", False),
        "without_wave_12": ("core", False),
    }
    actor_predictions, actor_metrics, actor_tuning = [], [], []
    participant_predictions, participant_metrics, intervals = [], [], []
    for analysis, (allowlist, impute) in settings.items():
        features = allowlist_features(allowlist, audit_dir)
        predictions, by_wave, tuning = run_actor_lowo(
            row_sets[analysis], features, allowlist, analysis,
            impute=impute, inner="group_kfold", audit_dir=audit_dir,
        )
        _, _, ap_summary = actor_average_precision_permutation(predictions)
        participant, participant_by_wave, participant_summary = build_participant_results(predictions)
        interval_records = whole_wave_intervals(analysis, by_wave, participant, participant_by_wave)
        participant.insert(0, "analysis", analysis)
        participant_by_wave.insert(0, "analysis", analysis)
        actor_predictions.append(predictions)
        actor_metrics.append(by_wave)
        actor_tuning.extend(tuning)
        participant_predictions.append(participant)
        participant_metrics.append(participant_by_wave)
        intervals.extend(interval_records)
        lookup = {record["metric"]: record for record in interval_records}
        summary[analysis] = {
            "rows": int(len(predictions)),
            "participants": int(predictions["participant_id"].nunique()),
            "waves": int(predictions["wave"].nunique()),
            "allowlist": allowlist,
            "median_imputation_from_training_rows": impute,
            "actor_mean_wave_roc_auc_minus_0_5": lookup["actor_mean_wave_roc_auc_minus_0_5"],
            "actor_average_precision": ap_summary,
            "actor_probability": {
                "mean_wave_log_loss": float(by_wave["log_loss"].mean()),
                "mean_wave_training_prevalence_log_loss": float(by_wave["training_prevalence_log_loss"].mean()),
                "mean_wave_brier_score": float(by_wave["brier_score"].mean()),
                "mean_wave_training_prevalence_brier_score": float(by_wave["training_prevalence_brier_score"].mean()),
            },
            "participant": {
                **participant_summary,
                "intervals": {
                    metric: lookup[metric]
                    for metric in lookup
                    if metric.startswith("participant_")
                },
            },
        }

    # Item 4: new actor.
    new_actor_predictions, new_actor_tuning = run_new_actor(core, audit_dir)
    summary["new_actor"] = {
        "rows": int(len(new_actor_predictions)),
        **new_actor_interval(new_actor_predictions),
    }

    # Item 5: couple benchmark and its 105-pair imputation sensitivity.
    couples = build_couples(frame, audit_dir)
    all_pair_membership = {
        int(row.fold): {
            "train": int(row.all_train_pairs),
            "test": int(row.all_test_pairs),
            "dropped": int(row.all_dropped_pairs),
        }
        for row in pd.read_csv(audit_dir / "couple_fold_membership.csv").itertuples()
    }
    couple_primary, primary_tuning, primary_membership = run_couple(
        couples[couples["core_complete"]], "couple_gender_ordered", "couple_primary",
        impute=False, expected_membership=EXPECTED_COMPLETE_CORE_COUPLE_MEMBERSHIP, audit_dir=audit_dir,
    )
    if len(couple_primary) != 825 or int(couple_primary["match"].sum()) != 132:
        raise ContractViolation("couple primary must test 825 pure couples with 132 matches")
    couple_sensitivity, sensitivity_tuning, sensitivity_membership = run_couple(
        couples, "couple_imputation_sensitivity", "couple_imputation_sensitivity",
        impute=True, expected_membership=all_pair_membership, audit_dir=audit_dir,
    )
    summary["couple_primary"] = {"pairs": 4_079, **couple_inference(couple_primary)}
    summary["couple_imputation_sensitivity"] = {"pairs": 4_184, **couple_inference(couple_sensitivity)}

    # Item 6: early-wave expectation.
    early = expectation_rows(frame, audit_dir)
    expectation_parts, expectation_waves = [], []
    for analysis, allowlist in (("expectation_core", "core"), ("expectation_core_plus", "expectation_waves_1_to_5")):
        predictions, by_wave, tuning = run_actor_lowo(
            early, allowlist_features(allowlist, audit_dir), allowlist, analysis,
            impute=False, inner="leave_one_wave_out", audit_dir=audit_dir,
        )
        expectation_parts.append(predictions)
        expectation_waves.append(by_wave[["analysis", "wave", "test_rows", "positive_rows", "selected_c", "roc_auc"]])
        actor_tuning.extend(tuning)
    if not expectation_parts[0]["row_index"].equals(expectation_parts[1]["row_index"]):
        raise ContractViolation("both expectation models must score the identical 1,800 rows")
    wide = (
        pd.concat(expectation_waves)
        .pivot(index="wave", columns="analysis", values="roc_auc")
        .sort_index()
    )
    differences = (wide["expectation_core_plus"] - wide["expectation_core"]).to_numpy()
    p_value, patterns = sign_flip_test(differences)
    expectation_table = wide.reset_index().rename(
        columns={"expectation_core": "core_roc_auc", "expectation_core_plus": "core_plus_expectation_roc_auc"}
    )
    expectation_table["difference"] = differences
    summary["expectation"] = {
        "rows": 1_800,
        "waves": [1, 2, 3, 4, 5],
        "per_wave_roc_auc_differences": dict(zip(map(int, wide.index), map(float, differences))),
        "mean_difference": float(differences.mean()),
        "sign_flip_p_value_one_sided": p_value,
        "minimum_attainable_p_value": 1 / 32,
        "bootstrap": False,
    }

    with TemporaryDirectory(prefix="matchmakers-m5-") as temporary:
        stage = Path(temporary)
        pd.concat(actor_predictions).to_csv(stage / "actor_sensitivity_predictions.csv", index=False)
        pd.concat(actor_metrics).to_csv(stage / "actor_sensitivity_metrics_by_wave.csv", index=False)
        pd.DataFrame.from_records(actor_tuning).to_csv(stage / "actor_sensitivity_tuning.csv", index=False)
        pd.concat(participant_predictions).to_csv(stage / "participant_sensitivity_predictions.csv", index=False)
        pd.concat(participant_metrics).to_csv(stage / "participant_sensitivity_metrics_by_wave.csv", index=False)
        pd.DataFrame.from_records(intervals).to_csv(stage / "sensitivity_intervals.csv", index=False)
        new_actor_predictions.to_csv(stage / "new_actor_predictions.csv", index=False)
        pd.DataFrame.from_records(new_actor_tuning).to_csv(stage / "new_actor_tuning.csv", index=False)
        pd.concat([couple_primary, couple_sensitivity]).to_csv(stage / "couple_predictions.csv", index=False)
        pd.DataFrame.from_records(primary_tuning + sensitivity_tuning).to_csv(stage / "couple_tuning.csv", index=False)
        pd.DataFrame.from_records(primary_membership + sensitivity_membership).to_csv(
            stage / "couple_membership_check.csv", index=False
        )
        pd.concat(expectation_parts).to_csv(stage / "expectation_predictions.csv", index=False)
        expectation_table.to_csv(stage / "expectation_by_wave.csv", index=False)
        patterns.to_csv(stage / "expectation_sign_flip_patterns.csv", index=False)
        write_json(stage / "m5_summary.json", summary)
        write_json(
            stage / "m5_manifest.json",
            {
                "milestone": 5,
                "environment": environment,
                "frozen_input_sha256": frozen_input_hashes(input_path, audit_dir),
                "randomness": {
                    "resampling": RESAMPLING_SEED,
                    "permutations": PERMUTATION_SEED,
                    "note": "LOWO, GroupKFold, LeaveOneGroupOut, actor folds, and couple membership "
                    "are deterministic; logistic lbfgs is non-stochastic.",
                },
                "estimands": {
                    "core_imputation": "new-event actor and 551-participant metrics with training-row medians",
                    "without_one_sided": "actor primary and participant metrics without ten one-sided rows",
                    "without_wave_12": "actor primary, actor AP, participant metrics over 20 waves",
                    "new_actor": "pooled OOF ROC AUC minus 0.5 under actor-grouped folds; partners may overlap",
                    "couple_primary": "pooled ROC AUC minus 0.5 over pure complete-core test couples",
                    "couple_imputation_sensitivity": "same, all 4,184 pairs with training-couple medians",
                    "expectation": "core plus expectation minus core, per-wave ROC AUC, waves 1-5",
                },
                "artifacts": ARTIFACT_NAMES,
            },
        )
        return commit_staged_artifacts(stage, output_dir, ARTIFACT_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DATA)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_V5)
    parser.add_argument("--output-dir", type=Path, default=M5_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace existing Milestone 5 artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_milestone_5(
        input_path=args.input, audit_dir=args.audit_dir, output_dir=args.output_dir, force=args.force
    )
    print("wrote Milestone 5 artifacts:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
