# Diabetes model comparison

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

Compares Random Forest and XGBoost on stratified 79/21 and 63/37
train/test splits using seed 571. Partitions from the two cuts can overlap, so the scores are not independent.

The workbook headers are read from Excel row 2. The first occurrence of
each exact repeated record is kept, and outcome spellings are mapped to 0/1.

Within each pipeline fit and cross-validation fold, the script parses numeric
text (including insulin units), applies the age and zero-reading rules, adds
missingness flags, imputes with seven uniformly weighted neighbours, and
scales the result to 0 to 1.

A 10% stratified holdout is reserved from each outer training portion before
five-fold grid search. The holdout is used for model curves. Each grid contains
eight candidate settings. Both the library-default model and tuned model are
refit on the full outer training data and scored on the untouched test data.

The plain models use library defaults apart from seed 571, one job, and
XGBoost's log loss setting. No class or sample weights are applied.

## Run

Put one `.xlsx` workbook in `../data` relative to this script. Then:

    python -m pip install -r requirements.txt
    python diabetes_model.py

Or select a workbook explicitly:

    python diabetes_model.py ../data/MLNN_assignment_data_2026A.xlsx

The workbook is read only. `results_summary.json` is written beside the script
and contains the workbook basename only. Plots are saved under `charts/` as
300-DPI PNG and SVG files.

## Outputs

The charts include class counts and shares, box plots with median dots,
lower-triangle Pearson correlations, grouped positive-share bars by age and
BMI groups, model curves, actual-by-predicted confusion matrices, feature
importance, and grouped masked mistake breakdowns.

Test metrics are listed in this order: F1, specificity, ROC AUC, PR AUC,
MCC, log loss, recall, precision, accuracy, balanced accuracy, and confusion
counts. The JSON also includes model settings, importances, and mistake
counts grouped by age band and number of missing predictors.
