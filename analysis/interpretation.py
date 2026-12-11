"""Interpretation tables promised in the proposal, kept apart from the locked milestones.

The proposal describes logistic regression as "an interpretable baseline whose
coefficients show the direction and strength of each trait's association with
matching" and promises to "inspect distributions and correlations between
traits". The charter's EDA plan adds trait means by outcome and match
prevalence by gender and number of dates. Everything here is descriptive: it
fits no new model choice and makes no causal claim.

* actor_coefficients_by_outer_wave.csv: standardized L2 logistic coefficients
  from refitting each Milestone 3 outer fold with its stored selected C. The
  refit's held-out scores are compared with the stored Milestone 3 scores.
* actor_coefficient_summary.csv and actor_coefficient_plot.png: mean and range
  across the 21 fits, plus odds ratios per one standard deviation. The range
  shows fold-to-fold stability, not a confidence interval (the folds share 19 of
  20 training waves).
* core_rating_correlations.csv: Pearson and Spearman correlations among the five
  self-ratings, one row per complete-core participant (542).
* core_rating_means_by_outcome.csv: row-level trait means for matched and
  unmatched dates, plus each trait's participant-level Spearman correlation with
  the participant's observed match rate (pooled across waves, not wave-adjusted).
* match_prevalence_by_gender_and_dates.csv: date-level prevalence by gender and
  participant match rates by number of dates.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from tempfile import TemporaryDirectory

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

from .data_audit import CORE_RATINGS
from .m3_actor_baseline import build_logistic_pipeline, validate_actor_primary_rows
from .milestone_common import (
    AUDIT_V5,
    M3_OUTPUT,
    RAW_DATA,
    ROOT,
    ContractViolation,
    commit_staged_artifacts,
    frozen_input_hashes,
    load_analysis_frame,
    refuse_existing_artifacts,
    sha256_file,
    validate_pinned_environment,
    write_json,
)


INTERPRETATION_OUTPUT = ROOT / "output" / "interpretation"
SCORE_TOLERANCE = 1e-6

ARTIFACT_NAMES = [
    "actor_coefficients_by_outer_wave.csv",
    "actor_coefficient_summary.csv",
    "actor_coefficient_plot.png",
    "core_rating_correlations.csv",
    "core_rating_means_by_outcome.csv",
    "match_prevalence_by_gender_and_dates.csv",
    "interpretation_manifest.json",
]

NAVY = "#0D2D3D"


def refit_coefficients(core: pd.DataFrame, m3_dir: Path, audit_dir: Path) -> tuple[pd.DataFrame, float]:
    """Refit each M3 outer fold with its stored C and return standardized coefficients."""
    stored_metrics = pd.read_csv(m3_dir / "actor_metrics_by_wave.csv").set_index("wave")
    stored_scores = pd.read_csv(m3_dir / "actor_outer_predictions.csv").set_index("row_index")["score"]
    features = list(CORE_RATINGS)
    records, max_difference = [], 0.0
    for wave in sorted(core["wave"].unique()):
        c_value = float(stored_metrics.loc[wave, "selected_c"])
        train = core[core["wave"] != wave]
        test = core[core["wave"] == wave]
        pipeline = build_logistic_pipeline(c_value, features, audit_dir=audit_dir)
        pipeline.fit(train[features], train["match"].to_numpy(dtype=int))
        scores = pipeline.predict_proba(test[features])[:, 1]
        difference = float(np.max(np.abs(scores - stored_scores.loc[test["row_index"]].to_numpy())))
        max_difference = max(max_difference, difference)
        model = pipeline.named_steps["logistic_regression"]
        records.append(
            {
                "outer_wave": int(wave),
                "selected_c": c_value,
                "intercept": float(model.intercept_[0]),
                **{feature: float(value) for feature, value in zip(features, model.coef_[0])},
                "max_abs_score_difference_vs_m3": difference,
            }
        )
    if max_difference > SCORE_TOLERANCE:
        raise ContractViolation(
            f"refit scores differ from stored Milestone 3 scores by {max_difference}"
        )
    return pd.DataFrame.from_records(records), max_difference


def summarize_coefficients(coefficients: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in CORE_RATINGS:
        values = coefficients[feature]
        rows.append(
            {
                "feature": feature,
                "mean_standardized_coefficient": float(values.mean()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "fits_positive": int((values > 0).sum()),
                "fits_negative": int((values < 0).sum()),
                "odds_ratio_per_sd": float(np.exp(values.mean())),
                "note": "association only; range is fold stability, not a confidence interval",
            }
        )
    return pd.DataFrame.from_records(rows)


def plot_coefficients(summary: pd.DataFrame, path: Path) -> None:
    ordered = summary.sort_values("mean_standardized_coefficient")
    fig, ax = plt.subplots(figsize=(6.8, 3.4), layout="constrained")
    y = np.arange(len(ordered))
    ax.axvline(0, color="#888888", linestyle="--", linewidth=1)
    ax.hlines(y, ordered["minimum"], ordered["maximum"], color=NAVY, linewidth=2, alpha=0.35)
    ax.scatter(ordered["mean_standardized_coefficient"], y, s=60, color=NAVY,
               edgecolors="white", linewidths=2, zorder=3)
    for position, row in zip(y, ordered.itertuples()):
        ax.annotate(f"OR {row.odds_ratio_per_sd:.2f}", (row.maximum, position), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#333333")
    ax.set_yticks(y, ordered["feature"])
    ax.set(title="Actor logistic coefficients per 1 SD of self-rating")
    ax.set_xlabel("Standardized coefficient (log-odds). Dot: mean of 21 held-out-event fits; "
                  "line: range across fits", fontsize=8.5)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def rating_correlations(core: pd.DataFrame) -> pd.DataFrame:
    people = core.groupby("participant_id")[CORE_RATINGS].first()
    if len(people) != 542:
        raise ContractViolation("trait correlations use the 542 complete-core participants")
    records = []
    for method in ("pearson", "spearman"):
        matrix = people.corr(method=method)
        for first_index, first in enumerate(CORE_RATINGS):
            for second in CORE_RATINGS[first_index + 1:]:
                records.append(
                    {
                        "method": method,
                        "unit": "participant",
                        "participants": int(len(people)),
                        "trait_a": first,
                        "trait_b": second,
                        "correlation": float(matrix.loc[first, second]),
                    }
                )
    return pd.DataFrame.from_records(records)


def means_by_outcome(core: pd.DataFrame) -> pd.DataFrame:
    people = core.groupby("participant_id").agg(
        **{feature: (feature, "first") for feature in CORE_RATINGS},
        match_rate=("match", "mean"),
    )
    records = []
    for feature in CORE_RATINGS:
        matched = core.loc[core["match"] == 1, feature]
        unmatched = core.loc[core["match"] == 0, feature]
        records.append(
            {
                "feature": feature,
                "mean_on_matched_dates": float(matched.mean()),
                "mean_on_unmatched_dates": float(unmatched.mean()),
                "difference": float(matched.mean() - unmatched.mean()),
                "matched_rows": int(len(matched)),
                "unmatched_rows": int(len(unmatched)),
                "participant_spearman_with_match_rate": float(
                    people[feature].corr(people["match_rate"], method="spearman")
                ),
                "note": "row means weight people by dates; Spearman pools waves and is not wave-adjusted",
            }
        )
    return pd.DataFrame.from_records(records)


def prevalence_tables(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for gender, group in frame.groupby("gender", sort=True):
        records.append(
            {
                "table": "date_prevalence_by_gender",
                "group": str(gender),
                "rows": int(len(group)),
                "participants": int(group["participant_id"].nunique()),
                "match_rate": float(group["match"].mean()),
            }
        )
    people = frame.groupby("participant_id").agg(dates=("match", "size"), matches=("match", "sum"))
    people["rate"] = people["matches"] / people["dates"]
    bins = pd.cut(people["dates"], bins=[0, 9, 14, 19, 22], labels=["5-9", "10-14", "15-19", "20-22"])
    if bins.isna().any():
        raise ContractViolation(f"dates per participant outside 5-22: {people['dates'].agg(['min', 'max'])}")
    for label, group in people.groupby(bins, observed=True, sort=True):
        records.append(
            {
                "table": "participant_match_rate_by_number_of_dates",
                "group": str(label),
                "rows": int(group["dates"].sum()),
                "participants": int(len(group)),
                "match_rate": float(group["rate"].mean()),
            }
        )
    return pd.DataFrame.from_records(records)


def build_interpretation(
    *,
    input_path: Path = RAW_DATA,
    audit_dir: Path = AUDIT_V5,
    m3_dir: Path = M3_OUTPUT,
    output_dir: Path = INTERPRETATION_OUTPUT,
    force: bool = False,
) -> list[Path]:
    environment = validate_pinned_environment()
    refuse_existing_artifacts(output_dir, ARTIFACT_NAMES, force)
    frame = load_analysis_frame(input_path, audit_dir)
    core = validate_actor_primary_rows(frame, audit_dir)

    coefficients, max_difference = refit_coefficients(core, m3_dir, audit_dir)
    summary = summarize_coefficients(coefficients)
    with TemporaryDirectory(prefix="matchmakers-interpretation-") as temporary:
        stage = Path(temporary)
        coefficients.to_csv(stage / "actor_coefficients_by_outer_wave.csv", index=False)
        summary.to_csv(stage / "actor_coefficient_summary.csv", index=False)
        plot_coefficients(summary, stage / "actor_coefficient_plot.png")
        rating_correlations(core).to_csv(stage / "core_rating_correlations.csv", index=False)
        means_by_outcome(core).to_csv(stage / "core_rating_means_by_outcome.csv", index=False)
        prevalence_tables(frame).to_csv(stage / "match_prevalence_by_gender_and_dates.csv", index=False)
        write_json(
            stage / "interpretation_manifest.json",
            {
                "analysis": "descriptive interpretation tables promised in the proposal",
                "environment": environment,
                "frozen_input_sha256": frozen_input_hashes(input_path, audit_dir),
                "milestone_3_input_sha256": {
                    f"output/m3/{name}": sha256_file(m3_dir / name)
                    for name in ("actor_metrics_by_wave.csv", "actor_outer_predictions.csv")
                },
                "coefficient_refit": {
                    "source": "Milestone 3 stored selected C per outer wave",
                    "max_abs_score_difference_vs_m3": max_difference,
                    "tolerance": SCORE_TOLERANCE,
                },
                "artifacts": ARTIFACT_NAMES,
            },
        )
        return commit_staged_artifacts(stage, output_dir, ARTIFACT_NAMES)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_DATA)
    parser.add_argument("--audit-dir", type=Path, default=AUDIT_V5)
    parser.add_argument("--m3-dir", type=Path, default=M3_OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=INTERPRETATION_OUTPUT)
    parser.add_argument("--force", action="store_true", help="Replace existing artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = build_interpretation(
        input_path=args.input,
        audit_dir=args.audit_dir,
        m3_dir=args.m3_dir,
        output_dir=args.output_dir,
        force=args.force,
    )
    print("wrote interpretation artifacts:")
    for path in paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
