# MLNN diabetes study: Random Forest vs XGBoost

## Reproducing the report

Use Python 3.12.16 in a fresh environment. From this folder, run `python -m pip install -r requirements.txt` before running the analysis. This installs the library versions used to reproduce the report, including XGBoost 3.1.2.

## Folder layout

```
project/
├── data/
│   └── MLNN_assignment_data_2026A.xlsx
└── code/                      # any name works
    ├── diabetes_model.py
    ├── requirements.txt
    └── README.md
```

The script finds the workbook one folder up, in `../data/`, based on where the script is saved, so it can be run from any working directory.

## Run

Install the packages in `requirements.txt` once, then from the `code/` folder:

```bash
python diabetes_model.py
```

## What it does

1. **Drop exact Excel repeats first.** Rows whose stored cells are identical are removed before any tidying (776 → 768 rows).
2. **Tidy the cells.** Units, quote marks and comma decimals are removed, the word "zero" becomes 0, and the ten outcome spellings become 0/1. `?`, `missing`, `-999` and empty cells become blanks.
3. **Two overlapping stratified cuts** with seed 571: 79/21 and 63/37 (train/test). Both cuts are drawn from the same 768 rows, so **all 162 test rows from 79/21 reappear inside the 285-row 63/37 test set** and the two cuts are overlapping partitions of one dataset rather than separate cohorts.
4. **Curve-check set.** Before any tuning, 15% of each cut's training rows are set aside (stratified). The default models, the grid search and the final fits all use the remaining *fit part*. The curve-check set is used only for the tree and boosting-round curves.
5. **Pipeline**, fitted on training rows only:
   - zeros in glucose, blood pressure, skin thickness, insulin and BMI become blanks, and so do ages outside 18 to 100
   - missingness flags are added
   - `KNNImputer(n_neighbors=7, weights="uniform")`
   - `MinMaxScaler` last
6. **Models.** Random Forest and XGBoost, each run with library defaults and again tuned with a small grid (8 settings each) over `StratifiedKFold(5)`, refit on ROC-AUC.
   - Weights are fixed: no class weighting (`class_weight=None`, `scale_pos_weight=1`) and uniform KNN weights.
   - `n_jobs=1` everywhere, XGBoost `nthread=1`, and BLAS/OpenMP limited to one thread.
   - XGBoost uses `eval_metric="logloss"`.
7. **Test scoring** at probability ≥ 0.5.

## Outputs (written beside the script)

- `results_summary.json`. One entry per run (`"79/21 \| RF \| tuned"`, …), starting with **F1 and specificity**, followed by accuracy, balanced accuracy, precision, recall, ROC-AUC, PR-AUC, MCC, log loss, TN/FP/FN/TP, then `settings` (model parameters, plus CV scores for tuned runs), `importances` (permutation, test ROC-AUC drop ± SD) and `mistake_groups_masked` (n, medians and blanks per FN / FP / TP / TN on the blanked readings). A final `study` block records all settings, with the workbook given by file name only, so the JSON is the same whichever folder you run from.
- `results_summary.csv`. The same metrics as a flat table.
- `charts/01_class_balance.png`. Horizontal class counts and percentages with the majority baseline; its label sits to the right of the dashed line.
- `charts/02_outcome_boxes.png`. Each measurement by outcome; ringed dots mark medians.
- `charts/03_pearson_lower.png`. Lower-triangle Pearson correlations.
- `charts/04_positive_rate_age_bmi.png`. One chart: age bands along the bottom, each with a BMI under 30 (`#777777`) and BMI 30 and over (`#222222`) bar, plus the overall positive rate. Rows with a blank age or BMI are left out.
- `charts/05_confusion_charts.png`. Actual vs predicted for all 8 runs.
- `charts/06_rf_trees_curve.png`. Curve-check ROC-AUC against **Trees** (from 1); `#222222` and `#777777` lines for the two cuts.
- `charts/07_xgb_rounds_curve.png`. Log loss against **Boosting rounds** (from 1); `#222222` for the curve-check set, `#777777` for the fit part.
- `charts/08_feature_importance.png`. Permutation importance for the tuned models.
- `charts/09_mistakes.png`. Missed diabetics vs wrongly flagged, for the tuned run with the best F1.

All charts are print-quality greyscale PNGs. The exploratory charts (01 to 04) and the mistakes chart use a plotting copy that has the clinical blanks applied but no imputation.

## Notes

- The two cuts can overlap (see step 3), so their scores are not independent.
- The scores will differ slightly from the earlier notebook. Every model is now trained on the fit part, which is 85% of the training rows, because the curve-check set is held out.
