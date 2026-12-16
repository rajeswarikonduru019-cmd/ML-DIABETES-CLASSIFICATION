#!/usr/bin/env python3
"""Compare Random Forest and XGBoost on the diabetes workbook."""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

try:
    from xgboost import XGBClassifier
except ImportError as exc:
    raise SystemExit(
        "XGBoost is required. Install dependencies from requirements.txt."
    ) from exc


SEED = 571
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

HEADER_MAP = {
    "pregnancies": "Pregnancies",
    "glucose_level (mg/dl)": "Glucose",
    "glucose": "Glucose",
    "blood pressure": "BloodPressure",
    "bloodpressure": "BloodPressure",
    "skin_thickness": "SkinThickness",
    "skin thickness": "SkinThickness",
    "insulin (mu u/ml)": "Insulin",
    "insulin": "Insulin",
    "bmi": "BMI",
    "diabetes_pedigree_func": "DiabetesPedigreeFunction",
    "diabetespedigreefunction": "DiabetesPedigreeFunction",
    "age": "Age",
    "outcome / target": "Outcome",
    "outcome": "Outcome",
    "target": "Outcome",
}

DARK = "#222222"
MID = "#777777"


def normalize_header(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


def parse_number(value):
    """Parse numeric cells/text; map textual and numeric missing markers."""
    if value is None or pd.isna(value):
        return np.nan

    if isinstance(value, (int, float, np.number)):
        number = float(value)
        if not np.isfinite(number) or number == -999:
            return np.nan
        return number

    text = str(value).strip().lower().strip('"').strip()
    if not text or text in {"?", "n/a", "na", "none", "null", "missing"}:
        return np.nan

    # Convert before clinical masking, so this is treated as numeric zero.
    if text == "zero":
        return 0.0

    text = text.replace(",", ".")
    unit_pattern = (
        r"\s*(mg\s*/\s*dl|mmhg|kg\s*/\s*m2|"
        r"(?:µ|μ|m)?u\s*u?\s*/\s*ml|"
        r"(?:µ|μ|m)?u\s*/\s*ml|miu\s*/\s*l)\s*$"
    )
    text = re.sub(unit_pattern, "", text, flags=re.IGNORECASE).strip()

    try:
        number = float(text)
    except ValueError:
        return np.nan

    if not np.isfinite(number) or number == -999:
        return np.nan
    return number


def parse_outcome(value):
    text = str(value).strip().strip('"').lower()
    if text in {"1", "1.0", "yes", "true", "positive", "pos"}:
        return 1
    if text in {"0", "0.0", "no", "false", "negative", "neg"}:
        return 0
    raise ValueError(f"Unrecognized outcome label: {value!r}")


def clinical_mask(frame):
    """Return a masked numeric copy after applying the clinical rules."""
    result = frame[FEATURES].copy()
    for column in FEATURES:
        result[column] = result[column].map(parse_number)

    result.loc[~result["Age"].between(18, 100), "Age"] = np.nan
    for column in ["BMI", "Insulin", "Glucose", "SkinThickness", "BloodPressure"]:
        result.loc[result[column] == 0, column] = np.nan
    return result


class ClinicalKNN(BaseEstimator, TransformerMixin):
    """Apply clinical missing rules, flag missingness, and KNN-impute."""

    def __init__(self, n_neighbors=7, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    @staticmethod
    def _as_frame(X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=FEATURES)
        return frame[FEATURES]

    def fit(self, X, y=None):
        masked = clinical_mask(self._as_frame(X))
        self.imputer_ = KNNImputer(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            keep_empty_features=True,
        )
        self.imputer_.fit(masked)
        return self

    def transform(self, X):
        masked = clinical_mask(self._as_frame(X))
        flags = masked.isna().to_numpy(dtype=float)
        filled = self.imputer_.transform(masked)
        return np.column_stack([filled, flags])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            FEATURES + [f"{column}_missing" for column in FEATURES],
            dtype=object,
        )


def find_workbook():
    if len(sys.argv) > 1:
        workbook = Path(sys.argv[1]).expanduser().resolve()
        if not workbook.is_file():
            raise SystemExit(f"Workbook not found: {workbook}")
        return workbook

    data_dir = (Path(__file__).resolve().parent / "../data").resolve()
    files = sorted(data_dir.glob("*.xlsx"))
    if len(files) != 1:
        names = ", ".join(path.name for path in files) or "none"
        raise SystemExit(
            f"Expected exactly one .xlsx workbook in {data_dir}; found: {names}. "
            "Pass a workbook path to select one explicitly."
        )
    return files[0]


def load_data(workbook):
    # Excel row 2 contains the headers; records start on row 3.
    raw = pd.read_excel(workbook, sheet_name=0, header=1)
    excel_rows = np.arange(3, len(raw) + 3)

    rename = {}
    for column in raw.columns:
        key = normalize_header(column)
        if key in HEADER_MAP:
            rename[column] = HEADER_MAP[key]
    raw = raw.rename(columns=rename)

    required = FEATURES + ["Outcome"]
    missing_headers = [column for column in required if column not in raw.columns]
    if missing_headers:
        raise ValueError("Missing required columns: " + ", ".join(missing_headers))

    # Remove exact repeated records, retaining their first occurrence.
    duplicate_mask = raw[required].duplicated(keep="first")
    removed_rows = excel_rows[duplicate_mask.to_numpy()].astype(int).tolist()
    retained_rows = excel_rows[~duplicate_mask.to_numpy()].astype(int)

    raw = raw.loc[~duplicate_mask].copy().reset_index(drop=True)

    # Preserve original predictor cells for run_split and model pipelines.
    data = raw[FEATURES + ["Outcome"]].copy()
    data["Outcome"] = data["Outcome"].map(parse_outcome).astype(int)
    data["ExcelRow"] = retained_rows

    # Make a separate masked copy only for missing counts and charts.
    masked_for_counts = clinical_mask(data[FEATURES])
    source_info = {
        "workbook_name": workbook.name,
        "records_before_deduplication": int(len(excel_rows)),
        "records_after_deduplication": int(len(data)),
        "duplicate_excel_rows_removed": removed_rows,
        "masked_missing_counts_by_feature": {
            column: int(masked_for_counts[column].isna().sum())
            for column in FEATURES
        },
        "outcome_counts": {
            "negative": int((data["Outcome"] == 0).sum()),
            "positive": int((data["Outcome"] == 1).sum()),
        },
    }
    return data, source_info


def make_pipeline(estimator):
    return Pipeline([
        ("clinical_knn", ClinicalKNN(n_neighbors=7, weights="uniform")),
        ("scale", MinMaxScaler()),
        ("model", estimator),
    ])


def model_specs():
    # Plain fits use library defaults apart from the requested settings.
    rf_default = RandomForestClassifier(
        random_state=SEED,
        n_jobs=1,
    )
    xgb_default = XGBClassifier(
        random_state=SEED,
        n_jobs=1,
        nthread=1,
        eval_metric="logloss",
    )

    # Each list contains exactly eight candidate settings.
    rf_grid = [
        {"model__n_estimators": [n], "model__max_depth": [depth],
         "model__min_samples_leaf": [leaf]}
        for n, depth, leaf in [
            (100, None, 1), (300, None, 1),
            (100, 8, 1),    (300, 8, 1),
            (100, None, 3), (300, None, 3),
            (100, 8, 3),    (300, 8, 3),
        ]
    ]
    xgb_grid = [
        {"model__n_estimators": [n], "model__max_depth": [depth],
         "model__learning_rate": [rate]}
        for n, depth, rate in [
            (100, 2, 0.03), (300, 2, 0.03),
            (100, 3, 0.10), (300, 3, 0.10),
            (100, 5, 0.10), (300, 5, 0.10),
            (100, 3, 0.20), (300, 3, 0.20),
        ]
    ]
    return {
        "RandomForest": (rf_default, rf_grid),
        "XGBoost": (xgb_default, xgb_grid),
    }


def metric_scores(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()

    return {
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else None,
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "pr_auc_average_precision": float(
            average_precision_score(y_true, probabilities)
        ),
        "mcc": float(matthews_corrcoef(y_true, predictions)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "recall_sensitivity": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "confusion_counts": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)
        },
    }


def save_figure(fig, charts_dir, stem):
    fig.tight_layout()
    fig.savefig(charts_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(charts_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def chart_class_counts(y, charts_dir):
    counts = pd.Series(y).value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    majority = int(counts.max())

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    bars = ax.barh(
        ["Negative", "Positive"],
        counts.to_numpy(),
        color=[MID, DARK],
        height=0.55,
    )
    ax.axvline(majority, color=DARK, linestyle="--", linewidth=1)
    for bar, count in zip(bars, counts.to_numpy()):
        share = count / total if total else 0
        ax.text(
            bar.get_width() + max(1, total * 0.01),
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({share:.1%})",
            va="center",
            color=DARK,
        )
    ax.set_title(f"Class counts and shares; majority count = {majority}")
    ax.set_xlabel("Records")
    ax.set_xlim(0, max(1, majority * 1.35))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color=MID, alpha=0.2)
    save_figure(fig, charts_dir, "masked_class_counts")


def chart_boxplots(data, charts_dir):
    fig, axes = plt.subplots(2, 4, figsize=(13, 7))
    for ax, feature in zip(axes.flat, FEATURES):
        groups = [
            data.loc[data["Outcome"] == label, feature].dropna().to_numpy()
            for label in (0, 1)
        ]
        ax.boxplot(
            groups,
            labels=["Negative", "Positive"],
            patch_artist=True,
            boxprops={"facecolor": MID, "alpha": 0.35},
            medianprops={"color": DARK, "linewidth": 1.5},
            whiskerprops={"color": MID},
            capprops={"color": MID},
            flierprops={
                "marker": ".",
                "markerfacecolor": DARK,
                "markeredgecolor": DARK,
                "markersize": 2,
            },
        )
        for x_pos, values in enumerate(groups, start=1):
            if len(values):
                ax.scatter(x_pos, np.median(values), color=DARK, s=24, zorder=4)
        ax.set_title(feature)
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", color=MID, alpha=0.2)
    fig.suptitle("Predictor box plots by outcome; dots mark medians")
    save_figure(fig, charts_dir, "masked_boxplots")


def chart_correlation(data, charts_dir):
    corr = data[FEATURES].corr(method="pearson")
    matrix = corr.to_numpy().copy()
    matrix[np.triu_indices_from(matrix, k=1)] = np.nan

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(
        np.ma.masked_invalid(matrix), vmin=-1, vmax=1, cmap="Greys"
    )
    ax.set_facecolor("white")
    ax.set_xticks(range(len(FEATURES)), FEATURES, rotation=45, ha="right")
    ax.set_yticks(range(len(FEATURES)), FEATURES)
    for i in range(len(FEATURES)):
        for j in range(i + 1):
            value = matrix[i, j]
            if np.isfinite(value):
                number_color = "white" if value >= 0.2 else DARK
                ax.text(
                    j, i, f"{value:.2f}", ha="center", va="center",
                    color=number_color, fontsize=8,
                )
    ax.set_title("Pearson correlations; upper half blank")
    fig.colorbar(image, ax=ax, shrink=0.75)
    save_figure(fig, charts_dir, "masked_pearson_lower_triangle")


def chart_positive_rate_age_bmi(data, charts_dir):
    age_edges = [18, 25, 35, 45, 55, 65, 101]
    age_labels = ["18–24", "25–34", "35–44", "45–54", "55–64", "65–100"]
    bmi_labels = ["BMI <25", "BMI ≥25"]

    tmp = data.loc[
        data["Age"].notna() & data["BMI"].notna(),
        ["Age", "BMI", "Outcome"],
    ].copy()
    tmp["Age band"] = pd.cut(
        tmp["Age"], age_edges, labels=age_labels,
        right=False, include_lowest=True,
    )
    tmp["BMI group"] = np.where(tmp["BMI"] < 25, bmi_labels[0], bmi_labels[1])

    rates = tmp.pivot_table(
        index="Age band",
        columns="BMI group",
        values="Outcome",
        aggfunc="mean",
        observed=False,
    ).reindex(index=age_labels, columns=bmi_labels)

    x = np.arange(len(age_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for offset, label, color in [
        (-width / 2, bmi_labels[0], MID),
        (width / 2, bmi_labels[1], DARK),
    ]:
        values = rates[label].to_numpy(dtype=float)
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            if np.isfinite(value):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.015,
                    f"{value:.0%}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=DARK,
                )

    ax.set_xticks(x, age_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Share positive")
    ax.set_xlabel("Age band")
    ax.set_title("Positive share by BMI group within each age band")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=MID, alpha=0.2)
    save_figure(fig, charts_dir, "masked_positive_share_age_bmi_bars")


def chart_confusion(y, probabilities, charts_dir, stem):
    matrix = confusion_matrix(
        y, (probabilities >= 0.5).astype(int), labels=[0, 1]
    )
    fig, ax = plt.subplots(figsize=(5.3, 4.2))
    ax.imshow(matrix, cmap="Greys", vmin=0, vmax=max(1, matrix.max()))
    ax.set_xticks([0, 1], ["Predicted negative", "Predicted positive"])
    ax.set_yticks([0, 1], ["Actual negative", "Actual positive"])
    ax.set_title("Actual by predicted")

    threshold = matrix.max() / 2
    for (i, j), value in np.ndenumerate(matrix):
        number_color = "white" if value > threshold else DARK
        ax.text(
            j, i, str(int(value)), ha="center", va="center",
            color=number_color, fontsize=12,
        )
    save_figure(fig, charts_dir, stem)


def chart_importance(fitted, charts_dir, stem):
    names = FEATURES + [f"{feature}_missing" for feature in FEATURES]
    importance = np.asarray(fitted.named_steps["model"].feature_importances_)
    order = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.asarray(names)[order], importance[order], color=MID)
    ax.set_title("Feature importance")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", color=MID, alpha=0.2)
    save_figure(fig, charts_dir, stem)

    return [
        {"feature": names[i], "importance": float(importance[i])}
        for i in np.argsort(importance)[::-1]
    ]


def chart_curve(template, params, train_x, train_y, hold_x, hold_y,
                model_name, split_name, charts_dir):
    counts = [1, 25, 50, 100, 200, 300, 500]
    train_auc, hold_auc = [], []

    for count in counts:
        candidate = clone(template).set_params(**params)
        candidate.set_params(model__n_estimators=count)
        candidate.fit(train_x, train_y)
        train_auc.append(
            roc_auc_score(train_y, candidate.predict_proba(train_x)[:, 1])
        )
        hold_auc.append(
            roc_auc_score(hold_y, candidate.predict_proba(hold_x)[:, 1])
        )

    x_label = "Trees" if model_name == "RandomForest" else "Boosting rounds"
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(counts, train_auc, color=DARK, marker="o", label="Training")
    ax.plot(counts, hold_auc, color=MID, marker="o", label="Training holdout")
    ax.set_xlabel(x_label)
    ax.set_ylabel("ROC AUC")
    ax.set_title(f"{model_name} curve — {split_name}")
    ax.set_xticks(counts)
    ax.set_xlim(left=1, right=max(counts))
    ax.legend(frameon=False)
    ax.grid(color=MID, alpha=0.2)
    save_figure(fig, charts_dir, f"{split_name}_{model_name}_curve")


def mistake_breakdown(y, probabilities, test_data):
    y = np.asarray(y)
    predicted = (probabilities >= 0.5).astype(int)
    mistakes = predicted != y
    masked = clinical_mask(test_data[FEATURES])
    missing_count = masked.isna().sum(axis=1).to_numpy()

    age_labels = ["18–24", "25–34", "35–44", "45–54", "55–64", "65–100"]
    age_bins = pd.cut(
        test_data["Age"], [18, 25, 35, 45, 55, 65, 101],
        labels=age_labels, right=False, include_lowest=True,
    ).astype(object).to_numpy()
    missing_bins = np.where(
        missing_count == 0, "0",
        np.where(missing_count <= 2, "1–2", "3+"),
    )

    return {
        "total_mistakes": int(mistakes.sum()),
        "by_actual_and_predicted": {
            "false_positive": int(np.sum((y == 0) & (predicted == 1))),
            "false_negative": int(np.sum((y == 1) & (predicted == 0))),
        },
        "by_age_band": {
            label: int(np.sum(mistakes & (age_bins == label)))
            for label in age_labels
        },
        "by_missing_predictor_count": {
            label: int(np.sum(mistakes & (missing_bins == label)))
            for label in ["0", "1–2", "3+"]
        },
    }, mistakes, age_bins, missing_bins


def chart_mistakes(y, probabilities, test_data, charts_dir, stem):
    breakdown, mistakes, age_bins, missing_bins = mistake_breakdown(
        y, probabilities, test_data
    )
    y = np.asarray(y)
    predicted = (probabilities >= 0.5).astype(int)
    false_positive = mistakes & (y == 0) & (predicted == 1)
    false_negative = mistakes & (y == 1) & (predicted == 0)

    age_labels = ["18–24", "25–34", "35–44", "45–54", "55–64", "65–100"]
    miss_labels = ["0", "1–2", "3+"]
    age_fp = [int(np.sum(false_positive & (age_bins == label)))
              for label in age_labels]
    age_fn = [int(np.sum(false_negative & (age_bins == label)))
              for label in age_labels]
    miss_fp = [int(np.sum(false_positive & (missing_bins == label)))
               for label in miss_labels]
    miss_fn = [int(np.sum(false_negative & (missing_bins == label)))
               for label in miss_labels]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    x = np.arange(len(age_labels))
    axes[0].bar(x - 0.18, age_fp, 0.36, color=DARK, label="False positive")
    axes[0].bar(x + 0.18, age_fn, 0.36, color=MID, label="False negative")
    axes[0].set_xticks(x, age_labels, rotation=25, ha="right")
    axes[0].set_title("Mistakes by age band")
    axes[0].set_ylabel("Count")
    axes[0].legend(frameon=False)

    x = np.arange(len(miss_labels))
    axes[1].bar(x - 0.18, miss_fp, 0.36, color=DARK, label="False positive")
    axes[1].bar(x + 0.18, miss_fn, 0.36, color=MID, label="False negative")
    axes[1].set_xticks(x, miss_labels)
    axes[1].set_xlabel("Missing predictors")
    axes[1].set_title("Mistakes by missingness")
    axes[1].legend(frameon=False)

    for ax in axes:
        ax.grid(axis="y", color=MID, alpha=0.2)
    fig.suptitle("Masked mistake breakdown; grouped counts only")
    save_figure(fig, charts_dir, stem)
    return breakdown


def run_split(data, split_name, test_size, charts_dir):
    x = data[FEATURES]
    y = data["Outcome"].to_numpy()

    outer = StratifiedShuffleSplit(
        n_splits=1, test_size=test_size, random_state=SEED
    )
    train_idx, test_idx = next(outer.split(x, y))
    train_x, test_x = x.iloc[train_idx], x.iloc[test_idx]
    train_y, test_y = y[train_idx], y[test_idx]
    test_data = data.iloc[test_idx].copy()

    # Reserve 10% of outer training before the five-fold search.
    holdout_split = StratifiedShuffleSplit(
        n_splits=1, test_size=0.10, random_state=SEED
    )
    dev_rel, hold_rel = next(holdout_split.split(train_x, train_y))
    dev_x, hold_x = train_x.iloc[dev_rel], train_x.iloc[hold_rel]
    dev_y, hold_y = train_y[dev_rel], train_y[hold_rel]

    result = {
        "split": split_name,
        "record_counts": {
            "outer_train": int(len(train_y)),
            "outer_test": int(len(test_y)),
            "grid_search_train": int(len(dev_y)),
            "pre_search_training_holdout": int(len(hold_y)),
        },
        "models": {},
    }

    for model_name, (default_estimator, grid) in model_specs().items():
        template = make_pipeline(default_estimator)

        # Plain/default fit, trained on all outer training rows.
        default_model = clone(template)
        default_model.fit(train_x, train_y)
        default_prob = default_model.predict_proba(test_x)[:, 1]

        # Grid search on development rows only; eight settings per model.
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        search = GridSearchCV(
            estimator=clone(template),
            param_grid=grid,
            scoring="roc_auc",
            cv=cv,
            refit=True,
            n_jobs=1,
            return_train_score=True,
            error_score="raise",
        )
        search.fit(dev_x, dev_y)

        chart_curve(
            template, search.best_params_, dev_x, dev_y, hold_x, hold_y,
            model_name, split_name, charts_dir,
        )

        # Tuned fit, refit on all outer training rows before test evaluation.
        tuned_model = clone(template).set_params(**search.best_params_)
        tuned_model.fit(train_x, train_y)
        tuned_prob = tuned_model.predict_proba(test_x)[:, 1]

        model_result = {}
        for variant, fitted, probabilities in [
            ("default", default_model, default_prob),
            ("tuned", tuned_model, tuned_prob),
        ]:
            stem = f"{split_name}_{model_name}_{variant}"
            chart_confusion(
                test_y, probabilities, charts_dir, f"{stem}_confusion"
            )
            importances = chart_importance(
                fitted, charts_dir, f"{stem}_importance"
            )
            mistakes = chart_mistakes(
                test_y, probabilities, test_data, charts_dir,
                f"{stem}_masked_mistakes",
            )
            model_result[variant] = {
                "settings": fitted.named_steps["model"].get_params(),
                "test_scores": metric_scores(test_y, probabilities),
                "feature_importance": importances,
                "masked_mistake_breakdown": mistakes,
            }

        model_result["grid_search"] = {
            "selection_metric": "ROC AUC",
            "folds": 5,
            "candidate_settings": 8,
            "best_mean_cv_roc_auc": float(search.best_score_),
            "best_settings": search.best_params_,
        }
        result["models"][model_name] = model_result

    return result


def json_safe(value):
    """Convert numpy values and nonfinite library defaults to JSON-safe values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    workbook = find_workbook()
    script_dir = Path(__file__).resolve().parent
    charts_dir = script_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    data, source_info = load_data(workbook)

    # Chart masking happens on a separate copy. The original predictor cells
    # in data are passed to run_split and then masked inside each model pipeline.
    chart_data = data.copy()
    chart_data[FEATURES] = clinical_mask(chart_data[FEATURES])
    chart_class_counts(chart_data["Outcome"], charts_dir)
    chart_boxplots(chart_data, charts_dir)
    chart_correlation(chart_data, charts_dir)
    chart_positive_rate_age_bmi(chart_data, charts_dir)

    summary = {
        "source": source_info,
        "random_seed": SEED,
        "preprocessing": {
            "headers_read_from_excel_row": 2,
            "training_predictors_preserved_as_loaded": True,
            "charts_and_missing_counts_use_separate_masked_copy": True,
            "zero_word_converted_to_numeric_before_clinical_rules": True,
            "unit_suffixes_parsed": [
                "mg/dL", "mmHg", "kg/m2", "uU/mL", "µU/mL", "mU/mL", "mIU/L"
            ],
            "numeric_missing_marker_minus_999": "treated as missing",
            "age_rule": "ages outside 18 through 100 become missing",
            "zero_rule": (
                "zero BMI, insulin, glucose, skin thickness, and blood "
                "pressure become missing"
            ),
            "pipeline_order": [
                "clinical masking",
                "missingness flags",
                "seven-neighbour uniform KNN imputation",
                "MinMax scaling to 0–1",
            ],
            "duplicates": "keep first exact occurrence",
        },
        "model_weighting": {
            "class_weights": "none",
            "sample_weights": "none",
            "xgboost_scale_pos_weight": 1,
            "xgboost_n_jobs": 1,
            "xgboost_nthread": 1,
            "xgboost_eval_metric": "logloss",
        },
        "splits": [
            run_split(data, "79_21", 0.21, charts_dir),
            run_split(data, "63_37", 0.37, charts_dir),
        ],
    }

    output = script_dir / "results_summary.json"
    output.write_text(
        json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n"
    )
    print(f"Workbook: {workbook.name}")
    print(f"Results: {output}")
    print(f"Charts: {charts_dir}")


if __name__ == "__main__":
    main()