"""Fit the frozen Milestone 4 tree and forest models and build the LOWO comparison.

Charter Version 5.2 locks this milestone:

* Decision tree: unscaled; max_depth in 2, 3, 4; min_samples_leaf in 10, 25, 50;
  no class weights.
* Random forest: unscaled; 500 trees; max_depth 3 or 5; min_samples_leaf 5, 10,
  or 25; max_features = sqrt; seed 4622; no class weights.
* Both use the five core self-ratings on the 8,273 complete-core rows under
  leave-one-wave-out (LOWO) outer validation only.
* Hyperparameters are selected on the uncalibrated inner score (unweighted mean
  per-wave ROC AUC from GroupKFold(n_splits=5, shuffle=False) inner out-of-fold
  predictions). Exact ties go to the shallower depth, then the larger minimum
  leaf, then lexical parameter order.
* Each inner-training set fits CalibratedClassifierCV(method="sigmoid",
  ensemble=True) on precomputed GroupKFold(n_splits=5, shuffle=False) wave
  splits; the combined calibrated inner-validation predictions set the F1
  threshold (at-least rule, highest threshold wins exact ties). The calibrated
  model is then refit on the full outer training set with precomputed grouped
  wave splits and predicts the held-out wave.
* One LOWO comparison table is rebuilt from saved fold predictions, including
  the Milestone 3 logistic predictions.
* The one-sided-row and wave-12 reruns do not apply to this milestone.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Sequence

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matchmakers-matplotlib")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "matchmakers-cache")
)

import matplotlib

matplotlib.use("Agg")
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier

from .data_audit import CORE_RATINGS
from .m3_actor_baseline import (
    RESAMPLING_REPETITIONS,
    RESAMPLING_SEED,
    SMALL_WAVES,
    actor_average_precision_permutation,
    choose_f1_threshold,
    validate_actor_primary_rows,
)
from .milestone_common import (
    AUDIT_V5,
    M3_OUTPUT,
    M4_OUTPUT,
    RAW_DATA,
    ContractViolation,
    assert_held_out_wave_separation,
    commit_staged_artifacts,
    frozen_input_hashes,
    load_analysis_frame,
    refuse_existing_artifacts,
    sha256_file,
    validate_feature_allowlist,
    validate_pinned_environment,
    write_json,
)


ESTIMATOR_SEED = 4622
FOREST_TREES = 500
TREE_DEPTHS = (2, 3, 4)
TREE_LEAVES = (10, 25, 50)
FOREST_DEPTHS = (3, 5)
FOREST_LEAVES = (5, 10, 25)
INNER_SPLITS = 5
CALIBRATION_SPLITS = 5

MODEL_ORDER = ("logistic", "tree", "forest")
FITTED_MODELS = ("tree", "forest")
MODEL_LABELS = {
    "logistic": "L2 logistic (Milestone 3)",
    "tree": "Decision tree",
    "forest": "Random forest",
}

M3_PREDICTIONS = "actor_outer_predictions.csv"
M3_METRICS = "actor_metrics_by_wave.csv"
M3_INTERVALS = "resampling_intervals.csv"
M3_SUMMARY = "m3_summary.json"

PREDICTION_COLUMNS = [
    "row_index",
    "wave",
    "participant_id",
    "actor_fold",
    "match",
    "score",
    "predicted_label",
    "outer_training_prevalence",
]

ARTIFACT_NAMES = [
    "tree_outer_predictions.csv",
    "forest_outer_predictions.csv",
    "tuning_by_outer_wave.csv",
    "tuning_by_inner_wave.csv",
    "calibration_splits.csv",
    "comparison_metrics_by_wave.csv",
    "comparison_table.csv",
    "comparison_resampling_draws.csv",
    "comparison_plot.png",
    "m4_summary.json",
    "m4_manifest.json",
]

NAVY = "#0D2D3D"
BLUE = "#3F7C8D"
CORAL = "#C65A36"
MODEL_COLORS = {"logistic": NAVY, "tree": BLUE, "forest": CORAL}


# ---------------------------------------------------------------------------
# Locked grids and estimators
# ---------------------------------------------------------------------------


def _preference_key(params: dict[str, Any]) -> tuple[int, int, str]:
    """Charter tie order: shallower depth, then larger leaf, then lexical order."""
    return (
        int(params["max_depth"]),
        -int(params["min_samples_leaf"]),
        json.dumps(params, sort_keys=True),
    )


def candidate_grid(model: str) -> list[dict[str, Any]]:
    """Return the frozen grid for a model in charter tie-preference order."""
    if model == "tree":
        grid = [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth in TREE_DEPTHS
            for leaf in TREE_LEAVES
        ]
    elif model == "forest":
        grid = [
            {"max_depth": depth, "min_samples_leaf": leaf}
            for depth in FOREST_DEPTHS
            for leaf in FOREST_LEAVES
        ]
    else:
        raise ContractViolation(f"Milestone 4 fits only tree and forest models: {model}")
    return sorted(grid, key=_preference_key)


def build_tree_estimator(
    model: str,
    params: dict[str, Any],
    features: Sequence[str],
    *,
    audit_dir: Path = AUDIT_V5,
) -> ClassifierMixin:
    """Construct the only tree or forest estimators the charter permits."""
    validate_feature_allowlist(features, "core", audit_dir=audit_dir, require_exact=True)
    if set(params) != {"max_depth", "min_samples_leaf"}:
        raise ContractViolation(f"unexpected tuned parameters: {sorted(params)}")
    if params not in candidate_grid(model):
        raise ContractViolation(f"{model} parameters are outside the frozen grid: {params}")
    if model == "tree":
        # random_state fixes the order in which equally good splits are considered;
        # the charter's seed 4622 applies to every stochastic estimator.
        return DecisionTreeClassifier(
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            class_weight=None,
            random_state=ESTIMATOR_SEED,
        )
    # n_jobs=1 keeps the forest's probability sums in a fixed order.
    return RandomForestClassifier(
        n_estimators=FOREST_TREES,
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        max_features="sqrt",
        class_weight=None,
        random_state=ESTIMATOR_SEED,
        n_jobs=1,
    )


def select_tree_params(scored: Sequence[tuple[dict[str, Any], float]]) -> dict[str, Any]:
    """Pick the highest inner score; exact ties keep the charter-preferred candidate."""
    ordered = sorted(scored, key=lambda item: _preference_key(item[0]))
    best_params, best_score = ordered[0][0], float(ordered[0][1])
    for params, score in ordered[1:]:
        if float(score) > best_score:
            best_params, best_score = params, float(score)
    return dict(best_params)


def grouped_splits(
    groups: np.ndarray, n_splits: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Materialize GroupKFold(shuffle=False) index pairs and assert wave separation."""
    splitter = GroupKFold(n_splits=n_splits, shuffle=False)
    placeholder = np.zeros((len(groups), 1))
    splits = [
        (np.asarray(fit, dtype=int), np.asarray(held, dtype=int))
        for fit, held in splitter.split(placeholder, groups=groups)
    ]
    for fit, held in splits:
        if set(groups[fit]) & set(groups[held]):
            raise ContractViolation("grouped split places one wave on both sides")
    covered = np.concatenate([held for _, held in splits])
    if len(covered) != len(groups) or len(np.unique(covered)) != len(groups):
        raise ContractViolation("grouped split validation folds do not partition the rows")
    return splits


def build_calibrated_model(
    model: str,
    params: dict[str, Any],
    features: Sequence[str],
    waves: np.ndarray,
    *,
    audit_dir: Path = AUDIT_V5,
) -> tuple[CalibratedClassifierCV, list[tuple[np.ndarray, np.ndarray]]]:
    """Sigmoid ensemble calibration over precomputed grouped wave splits."""
    splits = grouped_splits(waves, CALIBRATION_SPLITS)
    calibrated = CalibratedClassifierCV(
        estimator=build_tree_estimator(model, params, features, audit_dir=audit_dir),
        method="sigmoid",
        cv=splits,
        ensemble=True,
    )
    return calibrated, splits


# ---------------------------------------------------------------------------
# One outer wave
# ---------------------------------------------------------------------------


def _calibration_records(
    outer_wave: int,
    model: str,
    stage: str,
    inner_fold: int,
    waves: np.ndarray,
    splits: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[dict[str, Any]]:
    records = []
    for calibration_fold, (_, held) in enumerate(splits):
        for wave in sorted(set(waves[held])):
            records.append(
                {
                    "model": model,
                    "outer_wave": int(outer_wave),
                    "stage": stage,
                    "inner_fold": int(inner_fold),
                    "wave": int(wave),
                    "calibration_fold": int(calibration_fold),
                    "rows": int(np.sum(waves[held] == wave)),
                }
            )
    return records


def run_outer_wave(
    model: str,
    core: pd.DataFrame,
    outer_wave: int,
    audit_dir: Path,
) -> dict[str, Any]:
    """Tune, calibrate, threshold, refit, and predict one held-out wave."""
    features = list(CORE_RATINGS)
    train = core[core["wave"] != outer_wave].reset_index(drop=True)
    test = core[core["wave"] == outer_wave].reset_index(drop=True)
    assert_held_out_wave_separation(train["wave"], test["wave"], int(outer_wave))
    if train["wave"].nunique() != 20:
        raise ContractViolation("each LOWO outer training set must contain 20 waves")

    x = train[features]
    y = train["match"].to_numpy(dtype=int)
    groups = train["wave"].to_numpy(dtype=int)
    splits = grouped_splits(groups, INNER_SPLITS)
    for fit, held in splits:
        if outer_wave in groups[fit] or outer_wave in groups[held]:
            raise ContractViolation(f"outer wave {outer_wave} leaked into inner tuning data")
    inner_fold_by_row = np.full(len(train), -1, dtype=int)
    for inner_fold, (_, held) in enumerate(splits):
        inner_fold_by_row[held] = inner_fold

    # 1. Uncalibrated tuning on mean per-wave inner OOF ROC AUC.
    scored: list[tuple[dict[str, Any], float]] = []
    inner_records: list[dict[str, Any]] = []
    for params in candidate_grid(model):
        oof = np.full(len(train), np.nan, dtype=float)
        for fit, held in splits:
            estimator = build_tree_estimator(model, params, features, audit_dir=audit_dir)
            estimator.fit(x.iloc[fit], y[fit])
            oof[held] = estimator.predict_proba(x.iloc[held])[:, 1]
        if np.isnan(oof).any():
            raise ContractViolation(f"inner OOF predictions incomplete for wave {outer_wave}")
        per_wave = []
        for inner_wave in sorted(set(groups)):
            mask = groups == inner_wave
            if np.unique(y[mask]).size != 2:
                raise ContractViolation(
                    f"inner validation wave {inner_wave} lacks both outcome classes"
                )
            auc = float(roc_auc_score(y[mask], oof[mask]))
            per_wave.append(auc)
            inner_records.append(
                {
                    "model": model,
                    "outer_wave": int(outer_wave),
                    "max_depth": int(params["max_depth"]),
                    "min_samples_leaf": int(params["min_samples_leaf"]),
                    "inner_wave": int(inner_wave),
                    "inner_fold": int(np.unique(inner_fold_by_row[mask])[0]),
                    "validation_rows": int(mask.sum()),
                    "positive_rows": int(y[mask].sum()),
                    "roc_auc": auc,
                    "roc_auc_minus_0_5": auc - 0.5,
                }
            )
        scored.append((params, float(np.mean(per_wave))))

    selected = select_tree_params(scored)
    tuning_records = [
        {
            "model": model,
            "outer_wave": int(outer_wave),
            "max_depth": int(params["max_depth"]),
            "min_samples_leaf": int(params["min_samples_leaf"]),
            "mean_inner_wave_roc_auc": score,
            "selected": params == selected,
            "tie_rule": "shallower depth, then larger min_samples_leaf, then lexical order",
        }
        for params, score in scored
    ]

    # 2. Calibrated inner OOF predictions, fit only inside each inner-training set.
    calibration_records: list[dict[str, Any]] = []
    calibrated_oof = np.full(len(train), np.nan, dtype=float)
    for inner_fold, (fit, held) in enumerate(splits):
        calibrated, calibration_splits = build_calibrated_model(
            model, selected, features, groups[fit], audit_dir=audit_dir
        )
        calibrated.fit(x.iloc[fit], y[fit])
        calibrated_oof[held] = calibrated.predict_proba(x.iloc[held])[:, 1]
        calibration_records.extend(
            _calibration_records(
                outer_wave, model, "inner", inner_fold, groups[fit], calibration_splits
            )
        )
    if np.isnan(calibrated_oof).any():
        raise ContractViolation(f"calibrated inner OOF incomplete for wave {outer_wave}")
    threshold, inner_f1 = choose_f1_threshold(y, calibrated_oof)

    # 3. Calibrated refit on the full outer training set; predict the held-out wave.
    calibrated, calibration_splits = build_calibrated_model(
        model, selected, features, groups, audit_dir=audit_dir
    )
    calibrated.fit(x, y)
    calibration_records.extend(
        _calibration_records(outer_wave, model, "outer_refit", -1, groups, calibration_splits)
    )
    scores = calibrated.predict_proba(test[features])[:, 1]

    predictions = test[["row_index", "wave", "participant_id", "actor_fold", "match"]].copy()
    predictions["model"] = model
    predictions["max_depth"] = int(selected["max_depth"])
    predictions["min_samples_leaf"] = int(selected["min_samples_leaf"])
    predictions["f1_threshold"] = threshold
    predictions["inner_calibrated_oof_f1"] = inner_f1
    predictions["score"] = scores
    predictions["predicted_label"] = (scores >= threshold).astype(int)
    predictions["outer_training_prevalence"] = float(y.mean())
    return {
        "predictions": predictions,
        "tuning": tuning_records,
        "inner": inner_records,
        "calibration": calibration_records,
    }


def run_model(
    model: str, core: pd.DataFrame, audit_dir: Path, jobs: int
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run every LOWO fold. Folds are independent, so `jobs` never changes results."""
    waves = [int(wave) for wave in sorted(core["wave"].unique())]
    results = Parallel(n_jobs=jobs)(
        delayed(run_outer_wave)(model, core, wave, audit_dir) for wave in waves
    )
    predictions = (
        pd.concat([result["predictions"] for result in results], ignore_index=True)
        .sort_values("row_index")
        .reset_index(drop=True)
    )
    if len(predictions) != len(core) or predictions["row_index"].duplicated().any():
        raise ContractViolation(f"every complete-core row needs one {model} outer prediction")
    tuning = [record for result in results for record in result["tuning"]]
    inner = [record for result in results for record in result["inner"]]
    calibration = [record for result in results for record in result["calibration"]]
    return predictions, tuning, inner, calibration


# ---------------------------------------------------------------------------
# Comparison rebuilt from saved fold predictions
# ---------------------------------------------------------------------------


def load_saved_predictions(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    """Read saved outer predictions and assert all models cover identical rows."""
    loaded: dict[str, pd.DataFrame] = {}
    for model in MODEL_ORDER:
        frame = pd.read_csv(paths[model])
        missing = sorted(set(PREDICTION_COLUMNS) - set(frame.columns))
        if missing:
            raise ContractViolation(f"{model} predictions lack columns {missing}")
        loaded[model] = frame[PREDICTION_COLUMNS].sort_values("row_index").reset_index(drop=True)
    reference = loaded[MODEL_ORDER[0]]
    for model in MODEL_ORDER[1:]:
        for column in ("row_index", "wave", "match", "outer_training_prevalence"):
            if not np.allclose(
                reference[column].to_numpy(dtype=float),
                loaded[model][column].to_numpy(dtype=float),
                rtol=0,
                atol=1e-12,
            ):
                raise ContractViolation(
                    f"{model} predictions disagree with logistic predictions on {column}"
                )
    return loaded


def wave_metrics(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    records = []
    for wave, group in predictions.groupby("wave", sort=True):
        y = group["match"].to_numpy(dtype=int)
        scores = group["score"].to_numpy(dtype=float)
        labels = group["predicted_label"].to_numpy(dtype=int)
        baseline = group["outer_training_prevalence"].to_numpy(dtype=float)
        auc = float(roc_auc_score(y, scores))
        records.append(
            {
                "model": model,
                "wave": int(wave),
                "test_rows": int(len(group)),
                "positive_rows": int(y.sum()),
                "distinct_scores": int(np.unique(scores).size),
                "roc_auc": auc,
                "roc_auc_minus_0_5": auc - 0.5,
                "average_precision": float(average_precision_score(y, scores)),
                "log_loss": float(log_loss(y, scores, labels=[0, 1])),
                "brier_score": float(brier_score_loss(y, scores)),
                "training_prevalence_log_loss": float(log_loss(y, baseline, labels=[0, 1])),
                "training_prevalence_brier_score": float(brier_score_loss(y, baseline)),
                "model_f1": float(f1_score(y, labels, zero_division=0)),
                "model_precision": float(precision_score(y, labels, zero_division=0)),
                "model_recall": float(recall_score(y, labels, zero_division=0)),
                "all_positive_f1": float(
                    f1_score(y, np.ones(len(y), dtype=int), zero_division=0)
                ),
                "majority_negative_f1": float(
                    f1_score(y, np.zeros(len(y), dtype=int), zero_division=0)
                ),
            }
        )
    return pd.DataFrame.from_records(records)


def build_comparison(
    prediction_paths: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Rebuild the LOWO comparison table from saved fold predictions only."""
    predictions = load_saved_predictions(prediction_paths)
    by_wave = pd.concat(
        [wave_metrics(predictions[model], model) for model in MODEL_ORDER],
        ignore_index=True,
    )
    auc = by_wave.pivot(index="wave", columns="model", values="roc_auc_minus_0_5")[
        list(MODEL_ORDER)
    ].sort_index()
    waves = auc.index.to_numpy(dtype=int)
    if len(waves) != 21:
        raise ContractViolation("the comparison requires all 21 LOWO waves")

    # Same generator and draw shape as Milestone 3, so the logistic interval
    # reproduces it exactly and every model is resampled on identical waves.
    rng = np.random.default_rng(RESAMPLING_SEED)
    sampled = rng.integers(0, len(waves), size=(RESAMPLING_REPETITIONS, len(waves)))
    draws = pd.DataFrame({"replicate": np.arange(1, RESAMPLING_REPETITIONS + 1)})
    for model in MODEL_ORDER:
        draws[f"{model}_mean_wave_roc_auc_minus_0_5"] = auc[model].to_numpy()[sampled].mean(
            axis=1
        )
    for model in FITTED_MODELS:
        difference = (auc[model] - auc["logistic"]).to_numpy()
        draws[f"{model}_minus_logistic_roc_auc"] = difference[sampled].mean(axis=1)

    def interval(column: str) -> tuple[float, float]:
        lower, upper = np.percentile(draws[column], [2.5, 97.5])
        return float(lower), float(upper)

    rows = []
    for model in MODEL_ORDER:
        group = by_wave[by_wave["model"] == model]
        remaining = group[~group["wave"].isin(SMALL_WAVES)]
        lower, upper = interval(f"{model}_mean_wave_roc_auc_minus_0_5")
        # Same shuffled-score null as Milestone 3 (participant scores permuted
        # within wave, 2,000 permutations, default_rng(4624)) for every model.
        _, _, ap_null = actor_average_precision_permutation(predictions[model])
        row: dict[str, Any] = {
            "model": model,
            "label": MODEL_LABELS[model],
            "mean_wave_roc_auc_minus_0_5": float(group["roc_auc_minus_0_5"].mean()),
            "roc_auc_lower_95": lower,
            "roc_auc_upper_95": upper,
            "waves_below_chance": int((group["roc_auc_minus_0_5"] < 0).sum()),
            "small_wave_sensitivity_mean_roc_auc_minus_0_5": float(
                remaining["roc_auc_minus_0_5"].mean()
            ),
            "mean_wave_average_precision": float(group["average_precision"].mean()),
            "average_precision_shuffled_null_mean": float(ap_null["null_mean"]),
            "average_precision_permutation_p_value": float(ap_null["p_value"]),
            "interval_entirely_above_zero": bool(lower > 0),
            "mean_wave_log_loss": float(group["log_loss"].mean()),
            "mean_wave_training_prevalence_log_loss": float(
                group["training_prevalence_log_loss"].mean()
            ),
            "mean_wave_brier_score": float(group["brier_score"].mean()),
            "mean_wave_training_prevalence_brier_score": float(
                group["training_prevalence_brier_score"].mean()
            ),
            "mean_wave_model_f1": float(group["model_f1"].mean()),
            "mean_wave_all_positive_f1": float(group["all_positive_f1"].mean()),
            "mean_wave_majority_negative_f1": float(group["majority_negative_f1"].mean()),
            "difference_vs_logistic_roc_auc": np.nan,
            "difference_lower_95": np.nan,
            "difference_upper_95": np.nan,
            "waves_better_than_logistic": np.nan,
        }
        if model != "logistic":
            difference = auc[model] - auc["logistic"]
            d_lower, d_upper = interval(f"{model}_minus_logistic_roc_auc")
            row.update(
                {
                    "difference_vs_logistic_roc_auc": float(difference.mean()),
                    "difference_lower_95": d_lower,
                    "difference_upper_95": d_upper,
                    "waves_better_than_logistic": int((difference > 0).sum()),
                }
            )
        rows.append(row)
    table = pd.DataFrame.from_records(rows)
    summary = {
        "resamples": RESAMPLING_REPETITIONS,
        "seed": RESAMPLING_SEED,
        "cluster": "whole wave; identical wave draws for every model (paired)",
        "small_waves_excluded_in_sensitivity": list(SMALL_WAVES),
    }
    return by_wave, table, draws, summary


def check_logistic_matches_milestone_3(by_wave: pd.DataFrame, table: pd.DataFrame, m3_dir: Path) -> None:
    """The comparison's logistic rows must reproduce Milestone 3's stored results."""
    stored = pd.read_csv(m3_dir / M3_METRICS).sort_values("wave").reset_index(drop=True)
    rebuilt = by_wave[by_wave["model"] == "logistic"].sort_values("wave").reset_index(drop=True)
    for column in ("roc_auc", "average_precision", "log_loss", "brier_score", "model_f1"):
        if not np.allclose(stored[column], rebuilt[column], rtol=0, atol=1e-12):
            raise ContractViolation(f"rebuilt logistic {column} differs from Milestone 3")
    stored_summary = json.loads((m3_dir / M3_SUMMARY).read_text())
    stored_ap = stored_summary["actor_average_precision"]
    logistic_row = table.set_index("model").loc["logistic"]
    if not np.isclose(
        logistic_row["average_precision_permutation_p_value"], stored_ap["p_value"], rtol=0, atol=1e-12
    ):
        raise ContractViolation("rebuilt logistic average-precision p-value differs from Milestone 3")
    intervals = pd.read_csv(m3_dir / M3_INTERVALS).set_index("metric")
    stored_interval = intervals.loc["actor_mean_wave_roc_auc_minus_0_5"]
    logistic = table.set_index("model").loc["logistic"]
    for ours, theirs in (
        ("roc_auc_lower_95", "lower_95_percentile"),
        ("roc_auc_upper_95", "upper_95_percentile"),
    ):
        if not np.isclose(logistic[ours], stored_interval[theirs], rtol=0, atol=1e-12):
            raise ContractViolation("rebuilt logistic interval differs from Milestone 3")


def plot_comparison(by_wave: pd.DataFrame, table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.6), layout="constrained")
    rng = np.random.default_rng(0)  # display jitter only; never enters an estimate
    positions = {model: index for index, model in enumerate(reversed(MODEL_ORDER))}
    ax.axvline(0, color="#888888", linestyle="--", linewidth=1)
    for model in MODEL_ORDER:
        y = positions[model]
        values = by_wave.loc[by_wave["model"] == model, "roc_auc_minus_0_5"].to_numpy()
        ax.scatter(
            values,
            y + rng.uniform(-0.18, 0.18, size=len(values)),
            s=16,
            color=MODEL_COLORS[model],
            alpha=0.35,
            linewidths=0,
            zorder=2,
        )
        row = table.set_index("model").loc[model]
        ax.plot(
            [row["roc_auc_lower_95"], row["roc_auc_upper_95"]],
            [y, y],
            color=MODEL_COLORS[model],
            linewidth=2,
            solid_capstyle="round",
            zorder=3,
        )
        ax.scatter(
            [row["mean_wave_roc_auc_minus_0_5"]],
            [y],
            s=64,
            color=MODEL_COLORS[model],
            edgecolors="white",
            linewidths=2,
            zorder=4,
        )
        ax.annotate(
            f"{row['mean_wave_roc_auc_minus_0_5']:+.3f}",
            (row["roc_auc_upper_95"], y),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#333333",
        )
    ax.set_yticks(list(positions.values()), [MODEL_LABELS[m] for m in positions])
    ax.set(
        title="Held-out events: ROC AUC minus 0.5 by model",
        xlabel="ROC AUC minus 0.5 (0 = chance). Dots: 21 events; bar: mean and 95% whole-event interval",
    )
    ax.xaxis.label.set_size(8.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Milestone build
# ---------------------------------------------------------------------------


def build_summary(table: pd.DataFrame, resampling: dict[str, Any], tuning: pd.DataFrame) -> dict[str, Any]:
    selected = tuning[tuning["selected"]]
    selection_counts = {
        model: {
            f"max_depth={depth}, min_samples_leaf={leaf}": int(count)
            for (depth, leaf), count in group.groupby(["max_depth", "min_samples_leaf"]).size().items()
        }
        for model, group in selected.groupby("model")
    }
    return {
        "milestone": 4,
        "contract": {
            "rows": 8_273,
            "participants": 542,
            "waves": 21,
            "features": list(CORE_RATINGS),
            "outer_validation": "leave-one-wave-out",
            "inner_validation": "GroupKFold(n_splits=5, shuffle=False) over training waves",
            "tuning_score": "uncalibrated mean per-wave inner OOF ROC AUC",
            "tie_rule": "shallower depth, then larger min_samples_leaf, then lexical order",
            "calibration": "CalibratedClassifierCV(method='sigmoid', ensemble=True) on precomputed "
            "GroupKFold(n_splits=5, shuffle=False) wave splits inside each training set",
            "threshold": "calibrated inner OOF F1; at-least rule; highest threshold wins ties",
            "tree_grid": {"max_depth": list(TREE_DEPTHS), "min_samples_leaf": list(TREE_LEAVES)},
            "forest_grid": {
                "n_estimators": FOREST_TREES,
                "max_depth": list(FOREST_DEPTHS),
                "min_samples_leaf": list(FOREST_LEAVES),
                "max_features": "sqrt",
                "random_state": ESTIMATOR_SEED,
            },
            "scaling": "none for tree and forest",
            "class_weight": None,
            "not_rerun": "one-sided-row and wave-12 exclusions do not apply to Milestone 4",
        },
        "comparison": json.loads(table.to_json(orient="records")),
        "resampling": resampling,
        "selected_parameters_by_outer_wave": selection_counts,
    }


def build_milestone_4(
    *,
    input_path: Path = RAW_DATA,
    audit_dir: Path = AUDIT_V5,
    m3_dir: Path = M3_OUTPUT,
    output_dir: Path = M4_OUTPUT,
    force: bool = False,
    jobs: int = -1,
) -> list[Path]:
    environment = validate_pinned_environment()
    refuse_existing_artifacts(output_dir, ARTIFACT_NAMES, force)
    for name in (M3_PREDICTIONS, M3_METRICS, M3_INTERVALS, M3_SUMMARY):
        if not (m3_dir / name).is_file():
            raise ContractViolation(f"Milestone 4 requires Milestone 3 artifact {m3_dir / name}")
    frame = load_analysis_frame(input_path, audit_dir)
    core = validate_actor_primary_rows(frame, audit_dir)

    logistic = pd.read_csv(m3_dir / M3_PREDICTIONS)
    if set(logistic["row_index"]) != set(core["row_index"]):
        raise ContractViolation("Milestone 3 predictions do not cover the complete-core rows")

    fitted: dict[str, pd.DataFrame] = {}
    tuning_records: list[dict[str, Any]] = []
    inner_records: list[dict[str, Any]] = []
    calibration_records: list[dict[str, Any]] = []
    for model in FITTED_MODELS:
        predictions, tuning, inner, calibration = run_model(model, core, audit_dir, jobs)
        fitted[model] = predictions
        tuning_records.extend(tuning)
        inner_records.extend(inner)
        calibration_records.extend(calibration)

    tuning_table = pd.DataFrame.from_records(tuning_records).sort_values(
        ["model", "outer_wave", "max_depth", "min_samples_leaf"]
    )
    inner_table = pd.DataFrame.from_records(inner_records).sort_values(
        ["model", "outer_wave", "max_depth", "min_samples_leaf", "inner_wave"]
    )
    calibration_table = pd.DataFrame.from_records(calibration_records).sort_values(
        ["model", "outer_wave", "stage", "inner_fold", "wave"]
    )

    with TemporaryDirectory(prefix="matchmakers-m4-") as temporary:
        stage = Path(temporary)
        for model, predictions in fitted.items():
            predictions.to_csv(stage / f"{model}_outer_predictions.csv", index=False)
        tuning_table.to_csv(stage / "tuning_by_outer_wave.csv", index=False)
        inner_table.to_csv(stage / "tuning_by_inner_wave.csv", index=False)
        calibration_table.to_csv(stage / "calibration_splits.csv", index=False)

        # The comparison reads only the saved prediction files.
        by_wave, table, draws, resampling = build_comparison(
            {
                "logistic": m3_dir / M3_PREDICTIONS,
                "tree": stage / "tree_outer_predictions.csv",
                "forest": stage / "forest_outer_predictions.csv",
            }
        )
        check_logistic_matches_milestone_3(by_wave, table, m3_dir)
        by_wave.to_csv(stage / "comparison_metrics_by_wave.csv", index=False)
        table.to_csv(stage / "comparison_table.csv", index=False)
        draws.to_csv(stage / "comparison_resampling_draws.csv", index=False)
        plot_comparison(by_wave, table, stage / "comparison_plot.png")
        write_json(stage / "m4_summary.json", build_summary(table, resampling, tuning_table))

        manifest = {
            "milestone": 4,
            "environment": environment,
            "frozen_input_sha256": frozen_input_hashes(input_path, audit_dir),
            "milestone_3_input_sha256": {
                str(Path("output") / "m3" / name): sha256_file(m3_dir / name)
                for name in (M3_PREDICTIONS, M3_METRICS, M3_INTERVALS, M3_SUMMARY)
            },
            "randomness": {
                "stochastic_estimators": ESTIMATOR_SEED,
                "resampling": RESAMPLING_SEED,
                "note": "LOWO and GroupKFold are deterministic; parallelism is across "
                "independent outer waves and does not change results.",
            },
            "feature_contract": {
                "allowlist": "core",
                "features": list(CORE_RATINGS),
                "policy_file": "output/audit/v5/prohibited_features.json",
            },
            "fold_contract": {
                "outer": "leave-one-wave-out over the 21 observed waves",
                "inner": "GroupKFold(n_splits=5, shuffle=False) over each outer training set's 20 waves",
                "calibration": "GroupKFold(n_splits=5, shuffle=False) over each training set's waves; "
                "membership saved in calibration_splits.csv",
            },
            "artifacts": ARTIFACT_NAMES,
        }
        write_json(stage / "m4_manifest.json", manifest)
        return commit_staged_artifacts(stage, output_dir, ARTIFACT_NAMES)


def rebuild_comparison_only(*, m3_dir: Path = M3_OUTPUT, output_dir: Path = M4_OUTPUT) -> pd.DataFrame:
    """Recompute the comparison table from saved predictions without refitting or writing."""
    by_wave, table, _, _ = build_comparison(
        {
            "logistic": m3_dir / M3_PREDICTIONS,
            "tree": output_dir / "tree_outer_predictions.csv",
            "forest": output_dir / "forest_outer_predictions.csv",
        }
    )
    check_logistic_matches_milestone_3(by_wave, table, m3_dir)
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DATA)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_V5)
    parser.add_argument("--m3-dir", type=Path, default=M3_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=M4_OUTPUT)
    parser.add_argument("--jobs", type=int, default=-1, help="Parallel outer waves (default: all cores).")
    parser.add_argument(
        "--check-comparison",
        action="store_true",
        help="Rebuild the comparison table from saved predictions and print it; write nothing.",
    )
    parser.add_argument("--force", action="store_true", help="Replace existing Milestone 4 artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check_comparison:
        table = rebuild_comparison_only(m3_dir=args.m3_dir, output_dir=args.output_dir)
        print(table.to_string(index=False))
        return
    paths = build_milestone_4(
        input_path=args.input,
        audit_dir=args.audit_dir,
        m3_dir=args.m3_dir,
        output_dir=args.output_dir,
        force=args.force,
        jobs=args.jobs,
    )
    print("wrote Milestone 4 artifacts:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
