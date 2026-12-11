"""Stretch goal: do self-ratings predict matches differently for women and men?

Exploratory analysis added after charter Version 5.2; it is not part of the
locked primary or sensitivity contract and is labeled separately in every
artifact.

Design (reuses the locked Milestone 3 machinery so nothing new is tuned by hand):

* Rows: the 8,273 complete-core actor rows, split by the participant's own
  gender (4,117 female rows / 268 women; 4,156 male rows / 274 men). Gender is
  used only to subset rows, never as a model feature.
* Model: the Milestone 3 L2 logistic pipeline on the five core self-ratings,
  fitted separately within each gender. The charter limits secondary
  estimators to this pipeline, so trees and forests are not refitted here.
* Validation: leave-one-wave-out outer folds; C tuned on the frozen grid with
  GroupKFold(n_splits=5, shuffle=False) over the 20 training waves of that
  gender's rows, smaller C winning exact ties.
* Comparator: the pooled Milestone 3 logistic predictions, scored within each
  gender, so "gender-specific minus pooled" isolates the value of letting the
  coefficients differ by gender.
* Inference: 10,000 whole-wave resamples with default_rng(4623), using the
  same draws for every quantity. A match is mutual, so a woman's match and a
  man's match in the same wave are the same date; resampling whole waves keeps
  that dependence intact for the women-minus-men difference.
* Coefficients: standardized coefficients from each gender's 21 outer fits are
  saved and summarized descriptively (mean and range across folds); they carry
  no interval.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matchmakers-matplotlib")
)
os.environ.setdefault(
    "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "matchmakers-cache")
)

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data_audit import CORE_RATINGS
from .m3_actor_baseline import (
    RESAMPLING_REPETITIONS,
    RESAMPLING_SEED,
    SMALL_WAVES,
    build_logistic_pipeline,
    choose_f1_threshold,
    tune_outer_training_data,
    validate_actor_primary_rows,
)
from .milestone_common import (
    AUDIT_V5,
    M3_OUTPUT,
    RAW_DATA,
    ROOT,
    ContractViolation,
    assert_held_out_wave_separation,
    commit_staged_artifacts,
    frozen_input_hashes,
    load_analysis_frame,
    refuse_existing_artifacts,
    sha256_file,
    validate_pinned_environment,
    write_json,
)


GENDER_OUTPUT = ROOT / "output" / "stretch" / "gender_split"
GENDERS = ("female", "male")
GENDER_LABELS = {"female": "Women", "male": "Men"}
EXPECTED_ROWS = {"female": 4_117, "male": 4_156}
EXPECTED_PARTICIPANTS = {"female": 268, "male": 274}
M3_PREDICTIONS = "actor_outer_predictions.csv"

ARTIFACT_NAMES = [
    "gender_outer_predictions.csv",
    "gender_tuning_by_outer_wave.csv",
    "gender_coefficients_by_outer_wave.csv",
    "gender_coefficient_summary.csv",
    "gender_metrics_by_wave.csv",
    "gender_comparison_table.csv",
    "gender_resampling_draws.csv",
    "gender_split_plot.png",
    "gender_split_summary.json",
    "gender_split_manifest.json",
]

NAVY = "#0D2D3D"
CORAL = "#C65A36"
GENDER_COLORS = {"female": CORAL, "male": NAVY}


def split_by_gender(core: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split complete-core rows by the actor's own gender and assert the counts."""
    if core.groupby("participant_id")["gender"].nunique().max() != 1:
        raise ContractViolation("gender must be constant within participant")
    observed = set(core["gender"].astype(str))
    if observed != set(GENDERS):
        raise ContractViolation(f"complete-core gender levels must be {GENDERS}; observed={observed}")
    parts: dict[str, pd.DataFrame] = {}
    for gender in GENDERS:
        part = core[core["gender"].astype(str) == gender].reset_index(drop=True)
        if len(part) != EXPECTED_ROWS[gender]:
            raise ContractViolation(f"{gender} rows: expected {EXPECTED_ROWS[gender]}, got {len(part)}")
        if part["participant_id"].nunique() != EXPECTED_PARTICIPANTS[gender]:
            raise ContractViolation(f"{gender} participant count differs from the contract")
        lacking = [
            int(wave)
            for wave, group in part.groupby("wave")
            if group["match"].nunique() != 2
        ]
        if part["wave"].nunique() != 21 or lacking:
            raise ContractViolation(f"{gender} waves lacking both classes: {lacking}")
        parts[gender] = part
    return parts


def run_gender_lowo(
    rows: pd.DataFrame, gender: str, audit_dir: Path
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    """LOWO L2 logistic within one gender, mirroring the Milestone 3 primary."""
    features = list(CORE_RATINGS)
    prediction_parts = []
    tuning_records: list[dict[str, Any]] = []
    coefficient_records: list[dict[str, Any]] = []
    for outer_wave in sorted(rows["wave"].unique()):
        train = rows[rows["wave"] != outer_wave].reset_index(drop=True)
        test = rows[rows["wave"] == outer_wave].reset_index(drop=True)
        assert_held_out_wave_separation(train["wave"], test["wave"], int(outer_wave))
        selected_c, selected_oof, tuning, _ = tune_outer_training_data(
            train, int(outer_wave), features=features, audit_dir=audit_dir
        )
        for record in tuning:
            tuning_records.append({"gender": gender, **record})
        threshold, _ = choose_f1_threshold(train["match"].to_numpy(dtype=int), selected_oof)

        pipeline = build_logistic_pipeline(selected_c, features, audit_dir=audit_dir)
        pipeline.fit(train[features], train["match"].to_numpy(dtype=int))
        scores = pipeline.predict_proba(test[features])[:, 1]
        coefficients = pipeline.named_steps["logistic_regression"].coef_[0]
        coefficient_records.append(
            {
                "gender": gender,
                "outer_wave": int(outer_wave),
                "selected_c": selected_c,
                **{feature: float(value) for feature, value in zip(features, coefficients)},
            }
        )

        part = test[["row_index", "wave", "participant_id", "match"]].copy()
        part["gender"] = gender
        part["selected_c"] = selected_c
        part["f1_threshold"] = threshold
        part["score"] = scores
        part["predicted_label"] = (scores >= threshold).astype(int)
        part["outer_training_prevalence"] = float(train["match"].mean())
        prediction_parts.append(part)

    predictions = pd.concat(prediction_parts, ignore_index=True)
    if len(predictions) != len(rows) or predictions["row_index"].duplicated().any():
        raise ContractViolation(f"every {gender} row needs exactly one outer prediction")
    return predictions, tuning_records, coefficient_records


def per_wave_auc(frame: pd.DataFrame, score_column: str) -> pd.Series:
    return frame.groupby("wave", sort=True).apply(
        lambda group: float(roc_auc_score(group["match"], group[score_column])) - 0.5,
        include_groups=False,
    )


def build_gender_comparison(
    specific: pd.DataFrame, pooled: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score gender-specific and pooled predictions within each gender."""
    merged = specific.merge(
        pooled[["row_index", "match", "score"]].rename(
            columns={"score": "pooled_score", "match": "pooled_match"}
        ),
        on="row_index",
        how="left",
        validate="one_to_one",
    )
    if merged["pooled_score"].isna().any() or not merged["match"].equals(merged["pooled_match"]):
        raise ContractViolation("pooled Milestone 3 predictions do not align with gender rows")

    records = []
    columns: dict[str, pd.Series] = {}
    for gender in GENDERS:
        part = merged[merged["gender"] == gender]
        specific_auc = per_wave_auc(part, "score")
        pooled_auc = per_wave_auc(part, "pooled_score")
        columns[f"{gender}_specific"] = specific_auc
        columns[f"{gender}_pooled"] = pooled_auc
        for wave in specific_auc.index:
            group = part[part["wave"] == wave]
            records.append(
                {
                    "gender": gender,
                    "wave": int(wave),
                    "test_rows": int(len(group)),
                    "positive_rows": int(group["match"].sum()),
                    "gender_specific_roc_auc_minus_0_5": float(specific_auc[wave]),
                    "pooled_model_roc_auc_minus_0_5": float(pooled_auc[wave]),
                }
            )
    by_wave = pd.DataFrame.from_records(records)
    auc = pd.DataFrame(columns).sort_index()
    if len(auc) != 21 or auc.isna().any().any():
        raise ContractViolation("gender comparison requires all 21 waves for both genders")

    rng = np.random.default_rng(RESAMPLING_SEED)
    sampled = rng.integers(0, len(auc), size=(RESAMPLING_REPETITIONS, len(auc)))
    quantities = {
        "female_specific": auc["female_specific"],
        "male_specific": auc["male_specific"],
        "female_pooled": auc["female_pooled"],
        "male_pooled": auc["male_pooled"],
        "female_minus_male_specific": auc["female_specific"] - auc["male_specific"],
        "female_minus_male_pooled": auc["female_pooled"] - auc["male_pooled"],
        "female_specific_minus_pooled": auc["female_specific"] - auc["female_pooled"],
        "male_specific_minus_pooled": auc["male_specific"] - auc["male_pooled"],
    }
    descriptions = {
        "female_specific": "Women, women-only model",
        "male_specific": "Men, men-only model",
        "female_pooled": "Women, pooled Milestone 3 model",
        "male_pooled": "Men, pooled Milestone 3 model",
        "female_minus_male_specific": "Women minus men, gender-specific models",
        "female_minus_male_pooled": "Women minus men, pooled model",
        "female_specific_minus_pooled": "Women: own model minus pooled model",
        "male_specific_minus_pooled": "Men: own model minus pooled model",
    }
    draws = pd.DataFrame({"replicate": np.arange(1, RESAMPLING_REPETITIONS + 1)})
    rows = []
    for name, values in quantities.items():
        vector = values.to_numpy(dtype=float)
        draws[name] = vector[sampled].mean(axis=1)
        lower, upper = np.percentile(draws[name], [2.5, 97.5])
        kept = values[~values.index.isin(SMALL_WAVES)]
        rows.append(
            {
                "quantity": name,
                "description": descriptions[name],
                "mean_wave_roc_auc_minus_0_5": float(vector.mean()),
                "lower_95": float(lower),
                "upper_95": float(upper),
                "waves_above_zero": int((vector > 0).sum()),
                "small_wave_sensitivity_mean": float(kept.mean()),
            }
        )
    return by_wave, pd.DataFrame.from_records(rows), draws


def summarize_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    long = coefficients.melt(
        id_vars=["gender", "outer_wave", "selected_c"],
        value_vars=list(CORE_RATINGS),
        var_name="feature",
        value_name="standardized_coefficient",
    )
    summary = (
        long.groupby(["gender", "feature"], sort=False)["standardized_coefficient"]
        .agg(mean="mean", minimum="min", maximum="max")
        .reset_index()
    )
    summary["outer_fits"] = 21
    summary["note"] = "descriptive only; mean and range across the 21 LOWO outer fits"
    return summary


def plot_gender_split(table: pd.DataFrame, coefficients: pd.DataFrame, path: Path) -> None:
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.5, 4.0), layout="constrained", width_ratios=[1.1, 1]
    )
    lookup = table.set_index("quantity")
    rows = [
        ("female_specific", "female"),
        ("female_pooled", "female"),
        ("male_specific", "male"),
        ("male_pooled", "male"),
    ]
    labels = {
        "female_specific": "Women: women-only model",
        "female_pooled": "Women: pooled model",
        "male_specific": "Men: men-only model",
        "male_pooled": "Men: pooled model",
    }
    left.axvline(0, color="#888888", linestyle="--", linewidth=1)
    for position, (quantity, gender) in enumerate(reversed(rows)):
        row = lookup.loc[quantity]
        color = GENDER_COLORS[gender]
        hollow = quantity.endswith("pooled")
        left.plot([row["lower_95"], row["upper_95"]], [position] * 2, color=color, linewidth=2,
                  solid_capstyle="round")
        left.scatter([row["mean_wave_roc_auc_minus_0_5"]], [position], s=64, zorder=3,
                     color="white" if hollow else color, edgecolors=color, linewidths=2)
        left.annotate(f"{row['mean_wave_roc_auc_minus_0_5']:+.3f}", (row["upper_95"], position),
                      xytext=(8, 0), textcoords="offset points", va="center", fontsize=9,
                      color="#333333")
    left.set_yticks(range(len(rows)), [labels[q] for q, _ in reversed(rows)])
    left.set(title="Held-out ROC AUC minus 0.5 (0 = chance)")
    left.set_xlabel("Mean over 21 events and 95% whole-event interval", fontsize=8.5)

    summary = coefficients.groupby("gender")[list(CORE_RATINGS)].mean()
    y = np.arange(len(CORE_RATINGS))
    offset = 0.18
    right.axvline(0, color="#888888", linewidth=1)
    for shift, gender in ((offset, "female"), (-offset, "male")):
        right.barh(y[::-1] + shift, summary.loc[gender, list(CORE_RATINGS)], height=0.34,
                   color=GENDER_COLORS[gender], label=GENDER_LABELS[gender])
    right.set_yticks(y[::-1], CORE_RATINGS)
    right.set(title="Standardized coefficients (mean of 21 fits)")
    right.set_xlabel("Change in log-odds per 1 SD of self-rating (descriptive)", fontsize=8.5)
    right.legend(frameon=False, loc="lower right")

    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("Stretch goal: self-ratings and matching, by gender (exploratory)", fontsize=12)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_gender_split(
    *,
    input_path: Path = RAW_DATA,
    audit_dir: Path = AUDIT_V5,
    m3_dir: Path = M3_OUTPUT,
    output_dir: Path = GENDER_OUTPUT,
    force: bool = False,
) -> list[Path]:
    environment = validate_pinned_environment()
    refuse_existing_artifacts(output_dir, ARTIFACT_NAMES, force)
    if not (m3_dir / M3_PREDICTIONS).is_file():
        raise ContractViolation(f"gender split requires {m3_dir / M3_PREDICTIONS}")
    frame = load_analysis_frame(input_path, audit_dir)
    core = validate_actor_primary_rows(frame, audit_dir)
    parts = split_by_gender(core)

    predictions, tuning, coefficients = [], [], []
    for gender in GENDERS:
        gender_predictions, gender_tuning, gender_coefficients = run_gender_lowo(
            parts[gender], gender, audit_dir
        )
        predictions.append(gender_predictions)
        tuning.extend(gender_tuning)
        coefficients.extend(gender_coefficients)
    predictions_frame = pd.concat(predictions, ignore_index=True).sort_values("row_index")
    tuning_frame = pd.DataFrame.from_records(tuning)
    coefficient_frame = pd.DataFrame.from_records(coefficients)
    coefficient_summary = summarize_coefficients(coefficient_frame)

    pooled = pd.read_csv(m3_dir / M3_PREDICTIONS)
    by_wave, table, draws = build_gender_comparison(predictions_frame, pooled)

    summary = {
        "analysis": "stretch goal: gender split (exploratory, added after charter V5.2)",
        "rows": {gender: EXPECTED_ROWS[gender] for gender in GENDERS},
        "participants": {gender: EXPECTED_PARTICIPANTS[gender] for gender in GENDERS},
        "features": list(CORE_RATINGS),
        "model": "Milestone 3 L2 logistic pipeline fitted separately within each gender",
        "validation": "leave-one-wave-out; inner GroupKFold(5) C tuning, smaller C wins ties",
        "resampling": {
            "resamples": RESAMPLING_REPETITIONS,
            "seed": RESAMPLING_SEED,
            "cluster": "whole wave; identical draws for all quantities",
        },
        "comparison": table.to_dict(orient="records"),
        "coefficients": coefficient_summary.drop(columns="note").to_dict(orient="records"),
    }

    with TemporaryDirectory(prefix="matchmakers-gender-") as temporary:
        stage = Path(temporary)
        predictions_frame.to_csv(stage / "gender_outer_predictions.csv", index=False)
        tuning_frame.to_csv(stage / "gender_tuning_by_outer_wave.csv", index=False)
        coefficient_frame.to_csv(stage / "gender_coefficients_by_outer_wave.csv", index=False)
        coefficient_summary.to_csv(stage / "gender_coefficient_summary.csv", index=False)
        by_wave.to_csv(stage / "gender_metrics_by_wave.csv", index=False)
        table.to_csv(stage / "gender_comparison_table.csv", index=False)
        draws.to_csv(stage / "gender_resampling_draws.csv", index=False)
        plot_gender_split(table, coefficient_frame, stage / "gender_split_plot.png")
        write_json(stage / "gender_split_summary.json", summary)
        write_json(
            stage / "gender_split_manifest.json",
            {
                "analysis": "stretch_gender_split",
                "environment": environment,
                "frozen_input_sha256": frozen_input_hashes(input_path, audit_dir),
                "milestone_3_input_sha256": {
                    "output/m3/actor_outer_predictions.csv": sha256_file(m3_dir / M3_PREDICTIONS)
                },
                "source_columns": {
                    "speeddating.arff": ["row_index", "wave", "gender", *CORE_RATINGS, "match"],
                },
                "gender_use": "row subsetting only; never a model feature",
                "artifacts": ARTIFACT_NAMES,
            },
        )
        return commit_staged_artifacts(stage, output_dir, ARTIFACT_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DATA)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_V5)
    parser.add_argument("--m3-dir", type=Path, default=M3_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=GENDER_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace existing artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_gender_split(
        input_path=args.input,
        audit_dir=args.audit_dir,
        m3_dir=args.m3_dir,
        output_dir=args.output_dir,
        force=args.force,
    )
    print("wrote gender-split artifacts:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
