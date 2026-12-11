# The Matchmakers

Machine-learning analysis of self-perception and mutual-match outcomes in the
Columbia speed-dating dataset. The repository contains the frozen Version 5.2
project charter, the audited data contract, Milestone 2 exploratory analysis,
the Milestone 3 actor logistic baseline, the Milestone 4 decision-tree and
random-forest comparison, the Milestone 5 sensitivity analyses, and the
proposal's interpretation tables.

## Environment

The project uses Python 3.14.5 and the pinned packages in `requirements.lock`.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.lock
```

## Rebuild everything

Existing outputs are protected unless `--force` is supplied explicitly.

```bash
.venv/bin/python -m analysis.run_milestones --milestone all --force
```

Milestone 2 artifacts are written to `output/m2/`, Milestone 3 artifacts to
`output/m3/`, Milestone 4 to `output/m4/`, Milestone 5 to `output/m5/`, and
the interpretation tables to `output/interpretation/`. Milestone 4, the
interpretation tables, and the gender split read the saved Milestone 3
predictions, so build Milestone 3 first. Each step can be run alone with
`--milestone 2|3|4|5|interpretation|gender`.

## Milestone 4: tree and forest comparison

`analysis/m4_tree_forest_comparison.py` implements the charter's locked
leave-one-wave-out comparison on the same 8,273 complete-core rows and five
self-ratings as the logistic baseline:

| Model | Grid | Fixed settings |
|---|---|---|
| Decision tree | `max_depth` 2, 3, 4; `min_samples_leaf` 10, 25, 50 | unscaled, no class weights, seed 4622 |
| Random forest | `max_depth` 3, 5; `min_samples_leaf` 5, 10, 25 | 500 trees, `max_features="sqrt"`, unscaled, no class weights, seed 4622 |

For each held-out wave, hyperparameters are tuned on the uncalibrated mean
per-wave inner ROC AUC (`GroupKFold(5)` over the 20 training waves; ties go to
the shallower depth, then the larger leaf). The selected model is
sigmoid-calibrated with `CalibratedClassifierCV(ensemble=True)` on precomputed
grouped wave splits inside each training set, the F1 threshold comes from the
calibrated inner out-of-fold predictions, and the calibrated refit predicts the
held-out wave. `comparison_table.csv` is rebuilt from the three saved
prediction files and reports each model's mean ROC AUC minus 0.5 and its paired
difference from logistic regression with 10,000 whole-wave resamples (seed 4623).

```bash
# Fit tree and forest, then build the comparison (several minutes)
.venv/bin/python -m analysis.run_milestones --milestone 4 --force
# Rebuild and print the comparison table from saved predictions only
.venv/bin/python -m analysis.m4_tree_forest_comparison --check-comparison
```

## Milestone 5: sensitivity analyses

`analysis/m5_sensitivity.py` runs every charter sensitivity with the L2
logistic pipeline and labels each estimand separately in `m5_summary.json`:

| Analysis | Rows | Rule |
|---|---|---|
| Core imputation | 8,378 rows, 551 people | training-row medians plus `core_profile_missing`; actor and participant metrics |
| Without one-sided rows | 8,263 rows | actor primary (with AP and probability metrics) and participant metrics |
| Without wave 12 | 7,881 rows, 20 waves | actor primary, actor AP, participant metrics |
| New actor | 8,273 rows | five actor folds; pooled ROC AUC minus 0.5; participants resampled within wave |
| Couple | 4,079 pairs (825 test) | two-person fold rule; pooled ROC AUC; within-wave permutation p; wave-clustered interval |
| Couple imputation | 4,184 pairs (845 test) | training-couple medians plus gendered missing indicators |
| Expectation | 1,800 rows, waves 1-5 | core vs core plus `expected_num_interested_in_me`; exact 32-pattern sign-flip p |

## Interpretation tables

`analysis/interpretation.py` produces the descriptive tables promised in the
proposal: standardized logistic coefficients from each Milestone 3 outer fit
(refit with the stored C and checked against the stored scores), correlations
among the five self-ratings, trait means by outcome, and match prevalence by
gender and number of dates.

## Stretch goal: gender split (exploratory)

`analysis/stretch_gender_split.py` asks whether self-ratings predict matches
differently for women and men. It was added after charter Version 5.2 and is
labeled exploratory. It fits the Milestone 3 L2 logistic pipeline separately
within each gender (4,117 rows and 268 women; 4,156 rows and 274 men) under the
same leave-one-wave-out design and C grid. It then compares each gender's own
model with the pooled Milestone 3 predictions scored within that gender,
using 10,000 whole-wave resamples (seed 4623). Gender only subsets rows; it is
never a model feature. Standardized coefficients are saved per outer fit and
summarized descriptively. Artifacts are written to `output/stretch/gender_split/`.

```bash
.venv/bin/python -m analysis.run_milestones --milestone gender --force
```

## Verify

```bash
.venv/bin/python analysis/data_audit.py
.venv/bin/python -m unittest discover -s analysis/tests -v
```

The raw `speeddating.arff`, frozen charter, `analysis/data_audit.py`, and files
under `output/audit/` are treated as immutable inputs to every milestone.
