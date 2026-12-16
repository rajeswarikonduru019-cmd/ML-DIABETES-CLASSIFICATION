#!/usr/bin/env python3
"""
diabetes_model.py - Random Forest vs XGBoost on the MLNN diabetes workbook.

Run from anywhere:   python diabetes_model.py
Default data path:   ../data/MLNN_assignment_data_2026A.xlsx  (one folder up from this script)
Outputs (beside this script): results_summary.json, results_summary.csv, charts/*.png (300 dpi)

Study settings
  * drop exact repeats of the Excel rows (cells identical as stored) BEFORE tidying the
    cells (776 -> 768)
  * seed 571; two independent stratified train/test cuts: 79/21 and 63/37
  * from each cut's training rows, a small stratified curve-check set (15%) is pulled out
    BEFORE the grid search; defaults, the grid search and the final fits use the rest
    (the "fit part"); the curve-check set is only used for the tree / boosting-round curves
  * training pipeline: clinical zeros (glucose, blood pressure, skin thickness, insulin, BMI)
    and ages outside 18-100 -> blank; missingness flags; KNNImputer(7, uniform);
    MinMaxScaler last
  * RF and XGBoost as they come (library defaults) and tuned with a small grid over
    StratifiedKFold(5), refit on ROC-AUC
  * weights stay fixed: no class weighting (RF class_weight=None, XGB scale_pos_weight=1)
    and uniform KNN weights; none of them are tuned
  * one job and one thread everywhere; XGBoost evaluates log loss
  * results_summary.json records the workbook by file name only, so it is the same from any folder
"""
import os

# Thread limits must be set before numpy / sklearn / xgboost load their native libraries.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, roc_auc_score, average_precision_score,
                             matthews_corrcoef, log_loss, confusion_matrix)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"

SEED = 571
CUTS = {"79/21": 0.21, "63/37": 0.37}          # test share of each independent cut
CURVE_FRACTION = 0.15                          # curve-check share of each cut's training rows
CV_FOLDS = 5
THRESHOLD = 0.5                                # probability >= 0.5 -> predicted positive
PERM_REPEATS = 30

COLS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
        "insulin", "bmi", "dpf", "age"]
CLINICAL = ["glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"]
AGE_RANGE = (18, 100)

GRIDS = {
    "RF":  {"model__n_estimators": [200, 500],
            "model__max_depth": [None, 6],
            "model__min_samples_leaf": [1, 4]},
    "XGB": {"model__n_estimators": [200, 400],
            "model__max_depth": [3, 5],
            "model__learning_rate": [0.05, 0.1]},
}

NICE = {"pregnancies": "Pregnancies", "glucose": "Glucose (mg/dL)",
        "blood_pressure": "Blood pressure (mmHg)", "skin_thickness": "Skin thickness (mm)",
        "insulin": "Insulin (mu U/ml)", "bmi": "BMI (kg/m²)", "dpf": "Diabetes pedigree",
        "age": "Age (years)", "outcome": "Outcome"}

# Grey-only palette
INK, DARK, MID, LIGHT, PALE = "#1A1A1A", "#404040", "#7A7A7A", "#B5B5B5", "#E3E3E3"
NEG_C, POS_C = LIGHT, DARK
NEAR_BLACK, MID_GREY = "#222222", "#777777"      # the two shades for curves and the age x BMI chart


# --------------------------------------------------------------------------- loading
MISSING_TOKENS = {"missing", "?", "n/a", "na", "none", "null", ""}
OUTCOME_MAP = {"0": 0, "false": 0, "negative": 0, "neg": 0, "no": 0,
               "1": 1, "true": 1, "positive": 1, "pos": 1, "yes": 1}


def to_number(v):
    """Recover a reading written as text; blanks, ?, 'missing' and -999 become NaN."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return np.nan if v == -999 else float(v)
    s = str(v).strip()
    if s.lower() in MISSING_TOKENS:
        return np.nan
    s = s.strip("\"'").strip()
    s = re.sub(r"\s*(mg/dl|mmhg|kg/m2|mu u/ml)\s*$", "", s, flags=re.I)
    if s.lower() == "zero":
        s = "0"
    f = float(s.replace(",", "."))
    return np.nan if f == -999 else f


def load_data(path):
    """Read the sheet, drop exact repeats of the stored rows, then tidy the cells."""
    raw = pd.read_excel(path, header=1, dtype=object)     # headers sit in sheet row 2
    raw = raw.iloc[:, :9]
    raw.columns = COLS + ["outcome"]
    n_raw = len(raw)
    raw = raw.drop_duplicates().reset_index(drop=True)    # exact Excel repeats, before any tidying
    df = raw[COLS].apply(lambda col: col.map(to_number))
    df["outcome"] = raw["outcome"].map(lambda v: OUTCOME_MAP[str(v).strip().lower()])
    return df, n_raw


# --------------------------------------------------------------------------- pipeline
class ClinicalMask(BaseEstimator, TransformerMixin):
    """Stateless rule: impossible clinical zeros and out-of-range ages become blanks."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=COLS).copy()
        X[CLINICAL] = X[CLINICAL].replace(0, np.nan)
        lo, hi = AGE_RANGE
        X.loc[(X["age"] < lo) | (X["age"] > hi), "age"] = np.nan
        return X


def make_pipe(model):
    return Pipeline([
        ("mask", ClinicalMask()),
        ("impute", KNNImputer(n_neighbors=7, weights="uniform", add_indicator=True)),
        ("scale", MinMaxScaler()),
        ("model", model),
    ])


def make_rf():
    return RandomForestClassifier(random_state=SEED, n_jobs=1, class_weight=None)


def make_xgb():
    return XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss",
                         scale_pos_weight=1.0, verbosity=0)


MODELS = {"RF": make_rf, "XGB": make_xgb}
SHOWN_PARAMS = {
    "RF": ["n_estimators", "max_depth", "min_samples_leaf", "class_weight", "random_state", "n_jobs"],
    "XGB": ["n_estimators", "max_depth", "learning_rate", "scale_pos_weight", "eval_metric",
            "random_state", "n_jobs", "nthread"],
}


# --------------------------------------------------------------------------- scoring helpers
def clean(v):
    """JSON-safe number: NaN -> None, numpy -> python, floats rounded."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    return v


def score_block(y_true, p):
    """Metrics in the order the summary reports them (F1 and specificity first)."""
    yhat = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y_true, yhat, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "accuracy": accuracy_score(y_true, yhat),
        "balanced_accuracy": balanced_accuracy_score(y_true, yhat),
        "precision": precision_score(y_true, yhat, zero_division=0),
        "recall": recall_score(y_true, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y_true, p),
        "pr_auc": average_precision_score(y_true, p),
        "mcc": matthews_corrcoef(y_true, yhat),
        "log_loss": log_loss(y_true, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def model_settings(name, pipe):
    params = pipe.named_steps["model"].get_params()
    out = {}
    for k in SHOWN_PARAMS[name]:
        v = params.get(k)
        if name == "XGB" and v is None:
            v = "xgboost default"
        out[k] = clean(v) if not isinstance(v, str) else v
    return out


def group_labels(y_true, yhat):
    y_true = np.asarray(y_true)
    return np.select([(y_true == 1) & (yhat == 1), (y_true == 1) & (yhat == 0),
                      (y_true == 0) & (yhat == 1), (y_true == 0) & (yhat == 0)],
                     ["TP", "FN", "FP", "TN"], default="?")


GROUP_MEANING = {"FN": "missed diabetic", "FP": "wrongly flagged",
                 "TP": "caught diabetic", "TN": "correct negative"}


def mistake_groups(X_masked, y_true, p):
    """Medians of the masked (blanked, not imputed) readings per confusion group."""
    lab = group_labels(y_true, (p >= THRESHOLD).astype(int))
    out = {}
    for g in ["FN", "FP", "TP", "TN"]:
        sub = X_masked[lab == g]
        out[g] = {"meaning": GROUP_MEANING[g], "n": int(len(sub)),
                  "median": {c: clean(sub[c].median()) for c in COLS},
                  "blanks": {c: int(sub[c].isna().sum()) for c in COLS}}
    return out


def importances(pipe, X_test, y_test):
    pi = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                n_repeats=PERM_REPEATS, random_state=SEED, n_jobs=1)
    order = np.argsort(-pi.importances_mean)
    return {COLS[i]: {"mean_drop_roc_auc": clean(pi.importances_mean[i]),
                      "sd": clean(pi.importances_std[i])} for i in order}


# --------------------------------------------------------------------------- charts
def style():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": MID, "axes.labelcolor": INK,
        "xtick.color": DARK, "ytick.color": DARK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
        "savefig.dpi": 300, "savefig.bbox": "tight"})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png")
    plt.close(fig)


def chart_class_balance(y, folder):
    counts = y.value_counts().sort_index()
    pct = counts / counts.sum() * 100
    base = pct.max()
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.barh(["Negative (0)", "Positive (1)"], pct.values, color=[NEG_C, POS_C],
            height=0.55, edgecolor="white")
    for i, (c, p) in enumerate(zip(counts, pct)):
        ax.text(p + 1, i, f"{c} rows · {p:.1f}%", va="center", color=INK)
    ax.axvline(base, color=INK, ls="--", lw=1.2)
    ax.text(base + 2, 1.5, f"majority baseline {base:.1f}%\n(always predict negative)",
            ha="left", va="center", fontsize=8.5, color=INK)      # set to the right of the line
    ax.set_xlim(0, 100); ax.set_ylim(-0.5, 1.9); ax.set_xlabel("Share of rows (%)")
    ax.set_title(f"Class balance after dropping exact repeats (n = {len(y)})", loc="left")
    save(fig, folder, "01_class_balance")


def chart_outcome_boxes(plot_df, folder):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.4))
    for ax, col in zip(axes.flat, COLS):
        data = [plot_df.loc[plot_df.outcome == k, col].dropna() for k in (0, 1)]
        bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                        medianprops=dict(color="none"), whiskerprops=dict(color=MID),
                        capprops=dict(color=MID),
                        flierprops=dict(marker="o", ms=2.5, mfc=MID, mec="none", alpha=.5))
        for patch, c in zip(bp["boxes"], [NEG_C, POS_C]):
            patch.set(facecolor=c, edgecolor=DARK)
        for i, d in enumerate(data, 1):
            ax.plot(i, d.median(), "o", ms=8, mfc=INK if i == 1 else "white",
                    mec="white" if i == 1 else INK, mew=1.6, zorder=5)
        ax.set_xticks([1, 2], [f"Neg\nn={len(data[0])}", f"Pos\nn={len(data[1])}"])
        ax.set_title(NICE[col], loc="left", fontsize=10)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec="white", ms=8,
                               label="median (ringed dot)")], loc="upper right", frameon=False)
    fig.suptitle("Measurements by outcome (plotting copy: clinical zeros and impossible ages blanked)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "02_outcome_boxes")


def chart_pearson(plot_df, folder):
    corr = plot_df.corr(method="pearson")
    n = len(corr)
    shown = np.where(np.triu(np.ones((n, n), dtype=bool)), np.nan, corr.abs())
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(shown, cmap="Greys", vmin=0, vmax=1)
    for i in range(n):
        for j in range(i):
            r = corr.iat[i, j]
            ax.text(j, i, f"{r:+.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(r) > .55 else INK)
    labels = [NICE[c].split(" (")[0] for c in corr.columns]
    ax.set_xticks(range(n), labels, rotation=45, ha="right")
    ax.set_yticks(range(n), labels)
    ax.set_xlim(-0.5, n - 1.5); ax.set_ylim(n - 0.5, 0.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, shrink=.7)
    cb.set_label("|Pearson r|"); cb.outline.set_visible(False)
    ax.set_title("Pearson correlations, pairwise on the plotting copy", loc="left")
    save(fig, folder, "03_pearson_lower")


def chart_positive_rates(plot_df, folder):
    """One chart: age bands along the bottom, a cluster of BMI bars inside each band."""
    age_bins, age_lab = [18, 30, 40, 50, 60, 101], ["18–29", "30–39", "40–49", "50–59", "60+"]
    bmi_bins, bmi_lab = [0, 30, 1000], ["BMI under 30", "BMI 30 and over"]
    colours = [MID_GREY, NEAR_BLACK]
    overall = plot_df["outcome"].mean() * 100

    d = plot_df.dropna(subset=["age", "bmi"]).copy()
    d["age_band"] = pd.cut(d["age"], bins=age_bins, labels=age_lab, right=False)
    d["bmi_band"] = pd.cut(d["bmi"], bins=bmi_bins, labels=bmi_lab, right=False)
    g = d.groupby(["age_band", "bmi_band"], observed=False)["outcome"].agg(["mean", "size"])

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(age_lab))
    width = 0.38
    for j, (band, colour) in enumerate(zip(bmi_lab, colours)):
        xs = x + (j - 0.5) * width
        rates = [g.loc[(a, band), "mean"] * 100 if g.loc[(a, band), "size"] else 0.0 for a in age_lab]
        sizes = [int(g.loc[(a, band), "size"]) for a in age_lab]
        ax.bar(xs, rates, width * 0.92, color=colour, edgecolor="white", label=band)
        for xi, r, n in zip(xs, rates, sizes):
            text = f"{r:.0f}%\nn={n}" if n else "n=0"
            crosses = r + 1.2 < overall < r + 10         # label would cut the overall line
            ax.text(xi, r - 1.2 if crosses else r + 1.2, text, ha="center",
                    va="top" if crosses else "bottom", fontsize=7.5,
                    color="white" if crosses else INK)
    ax.axhline(overall, color=INK, ls="--", lw=1.1)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=INK, ls="--", lw=1.1))
    labels.append(f"overall positive rate {overall:.1f}%")
    ax.legend(handles, labels, frameon=False, loc="upper left", ncol=3, fontsize=8.5)
    ax.set_xticks(x, age_lab)
    ax.set_xlabel("Age band (years)"); ax.set_ylabel("Positive outcome (%)")
    ax.set_ylim(0, 100)
    dropped = len(plot_df) - len(d)
    ax.set_title("Positive rate by age band, split by BMI"
                 + (f"  ({dropped} rows with a blank age or BMI excluded)" if dropped else ""), loc="left")
    fig.tight_layout()
    save(fig, folder, "04_positive_rate_age_bmi")


def chart_confusion(runs, folder):
    order = [("RF", "default"), ("RF", "tuned"), ("XGB", "default"), ("XGB", "tuned")]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for r, cut in enumerate(CUTS):
        for c, (name, setting) in enumerate(order):
            ax = axes[r, c]
            s = runs[(cut, name, setting)]["scores"]
            cm = np.array([[s["tn"], s["fp"]], [s["fn"], s["tp"]]])
            ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.1)
            for i in range(2):
                for j in range(2):
                    v = cm[i, j]
                    tag = [["TN", "FP"], ["FN", "TP"]][i][j]
                    ax.text(j, i, f"{tag}\n{v}\n{v / cm.sum() * 100:.1f}%", ha="center",
                            va="center", fontsize=9.5,
                            color="white" if v > cm.max() * 0.55 else INK)
            ax.set_xticks([0, 1], ["0", "1"]); ax.set_yticks([0, 1], ["0", "1"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"{cut} · {name} {setting}", loc="left", fontsize=10)
    fig.suptitle(f"Confusion charts on the held-out test rows (probability ≥ {THRESHOLD} → 1)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "05_confusion_charts")


def chart_tree_curves(curves, folder):
    sty = {"79/21": dict(color=NEAR_BLACK, ls="-"), "63/37": dict(color=MID_GREY, ls="--")}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for cut in CUTS:
        auc = curves[(cut, "RF")]
        k = np.arange(1, len(auc) + 1)
        ax.plot(k, auc, lw=1.8, label=f"{cut} cut", **sty[cut])
        b = int(np.argmax(auc))
        ax.plot(k[b], auc[b], "o", ms=7, mfc="white", mec=sty[cut]["color"], mew=1.6)
    ax.set_xlim(1, None)
    ax.set_xlabel("Trees"); ax.set_ylabel("Curve-check ROC-AUC")
    ax.set_title("Random forest (tuned settings): ROC-AUC as trees are added", loc="left")
    ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", color=PALE, lw=.8)
    fig.text(0.01, -0.07, f"Open circle = best value. Curve-check set = {CURVE_FRACTION:.0%} of each "
             "cut's training rows, held out before the grid search.", fontsize=8, color=MID)
    save(fig, folder, "06_rf_trees_curve")


def chart_round_curves(curves, folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, cut in zip(axes, CUTS):
        fit_ll, chk_ll = curves[(cut, "XGB")]
        k = np.arange(1, len(fit_ll) + 1)
        ax.plot(k, fit_ll, color=MID_GREY, lw=1.8, label="fit part")
        ax.plot(k, chk_ll, color=NEAR_BLACK, lw=1.8, label="curve-check set")
        b = int(np.argmin(chk_ll))
        ax.plot(k[b], chk_ll[b], "o", ms=7, mfc="white", mec=NEAR_BLACK, mew=1.6)
        ax.annotate(f"lowest at round {k[b]}", (k[b], chk_ll[b]), xytext=(8, 10),
                    textcoords="offset points", fontsize=8.5)
        ax.set_xlim(1, len(k)); ax.set_xlabel("Boosting rounds")
        ax.grid(axis="y", color=PALE, lw=.8); ax.set_title(f"{cut} cut", loc="left")
    axes[0].set_ylabel("Log loss"); axes[1].legend(frameon=False)
    fig.suptitle("XGBoost (tuned settings): log loss by boosting round",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "07_xgb_rounds_curve")


def chart_importance(runs, folder):
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for r, cut in enumerate(CUTS):
        for c, name in enumerate(["RF", "XGB"]):
            imp = runs[(cut, name, "tuned")]["importances"]
            feats = list(imp)[::-1]                       # smallest at the bottom
            means = [imp[f]["mean_drop_roc_auc"] for f in feats]
            sds = [imp[f]["sd"] for f in feats]
            ax = axes[r, c]
            ax.barh([NICE[f].split(" (")[0] for f in feats], means, xerr=sds, height=0.6,
                    color=[DARK if m == max(means) else LIGHT for m in means],
                    error_kw=dict(ecolor=MID, lw=1, capsize=2))
            ax.axvline(0, color=MID, lw=.8)
            ax.set_title(f"{cut} · {name} tuned", loc="left", fontsize=10)
    for ax in axes[1]:
        ax.set_xlabel("Mean drop in test ROC-AUC when shuffled")
    fig.suptitle(f"Permutation feature importance ({PERM_REPEATS} repeats, tuned models)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    save(fig, folder, "08_feature_importance")


def chart_mistakes(X_masked, y_true, p, label, folder):
    lab = group_labels(y_true, (p >= THRESHOLD).astype(int))
    groups = ["TP", "FN", "FP", "TN"]
    colour = {"TP": LIGHT, "FN": INK, "FP": INK, "TN": LIGHT}
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, col in zip(axes.flat, COLS):
        for i, g in enumerate(groups):
            v = X_masked.loc[lab == g, col].dropna()
            ax.scatter(i + rng.uniform(-.18, .18, len(v)), v, s=7, color=colour[g], alpha=.6, lw=0)
            if len(v):
                ax.plot(i, v.median(), "o", ms=10, mfc="white", mec=INK, mew=2, zorder=5)
        ax.axvline(1.5, color=PALE, lw=1)
        ax.set_xticks(range(4), [f"{g}\nn={(lab == g).sum()}" for g in groups], fontsize=8.5)
        ax.set_title(NICE[col], loc="left", fontsize=10)
    fig.suptitle(f"Mistakes of {label}: missed diabetics (FN) vs wrongly flagged (FP)",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, -0.01, "Dark dots = mistakes, light dots = correct calls; ringed dot = group median "
             "(masked readings, blanks left out). Left of the line: actual positives; right: actual negatives.",
             fontsize=8.5, color=MID)
    fig.tight_layout()
    save(fig, folder, "09_mistakes")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA, help="path to the Excel workbook")
    ap.add_argument("--out", type=Path, default=HERE, help="folder for results and charts/")
    args = ap.parse_args()

    out_dir = args.out
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    style()

    # 1. load: exact Excel repeats dropped first, then the cells are tidied
    df, n_raw = load_data(args.data)
    X, y = df[COLS], df["outcome"]
    print(f"rows: {n_raw} -> {len(df)} after dropping {n_raw - len(df)} exact Excel repeats "
          f"({int(y.sum())} positive, {int((y == 0).sum())} negative)")

    # plotting copy with the clinical blanks (no imputation)
    plot_df = pd.concat([ClinicalMask().transform(X), y], axis=1)

    # 2. fit and score
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    runs, curves, pipes = {}, {}, {}
    for cut, test_size in CUTS.items():
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, stratify=y,
                                                  random_state=SEED)
        # curve-check set pulled out before any tuning
        X_fit, X_chk, y_fit, y_chk = train_test_split(X_tr, y_tr, test_size=CURVE_FRACTION,
                                                      stratify=y_tr, random_state=SEED)
        print(f"\ncut {cut}: fit part {len(X_fit)}, curve-check {len(X_chk)}, test {len(X_te)} "
              f"(test positives {int(y_te.sum())})")
        X_te_masked = ClinicalMask().transform(X_te)

        for name, make in MODELS.items():
            default = make_pipe(make()).fit(X_fit, y_fit)
            gs = GridSearchCV(make_pipe(make()), GRIDS[name], cv=cv, n_jobs=1, refit="roc_auc",
                              scoring={"roc_auc": "roc_auc", "balanced_accuracy": "balanced_accuracy"})
            gs.fit(X_fit, y_fit)
            best = gs.best_index_
            cv_info = {"cv_roc_auc": clean(gs.cv_results_["mean_test_roc_auc"][best]),
                       "cv_balanced_accuracy": clean(gs.cv_results_["mean_test_balanced_accuracy"][best])}

            for setting, pipe in [("default", default), ("tuned", gs.best_estimator_)]:
                pipes[(cut, name, setting)] = pipe
                p = pipe.predict_proba(X_te)[:, 1]
                runs[(cut, name, setting)] = {
                    "scores": score_block(y_te, p),
                    "settings": {**model_settings(name, pipe),
                                 **({"grid_search": cv_info} if setting == "tuned" else {})},
                    "importances": importances(pipe, X_te, y_te),
                    "mistake_groups_masked": mistake_groups(X_te_masked, y_te, p),
                    "_p": p, "_X_te_masked": X_te_masked, "_y_te": y_te,
                }
                s = runs[(cut, name, setting)]["scores"]
                print(f"  {name:<3} {setting:<7} F1 {s['f1']:.3f}  spec {s['specificity']:.3f}  "
                      f"ROC-AUC {s['roc_auc']:.3f}  bal.acc {s['balanced_accuracy']:.3f}")

        # 3. curves on the curve-check set (tuned settings, trained on the fit part)
        rf_pipe = pipes[(cut, "RF", "tuned")]          # already trained on the fit part
        prep, forest = rf_pipe[:-1], rf_pipe.named_steps["model"]
        Z_chk = prep.transform(X_chk)
        tree_p = np.array([t.predict_proba(Z_chk)[:, 1] for t in forest.estimators_])
        running = np.cumsum(tree_p, axis=0) / np.arange(1, len(tree_p) + 1)[:, None]
        curves[(cut, "RF")] = np.array([roc_auc_score(y_chk, r) for r in running])

        xgb_pipe = clone(pipes[(cut, "XGB", "tuned")])   # same settings, refit with eval history
        prep = xgb_pipe[:-1].fit(X_fit, y_fit)
        booster = xgb_pipe.named_steps["model"]
        Z_fit, Z_chk = prep.transform(X_fit), prep.transform(X_chk)
        booster.fit(Z_fit, y_fit, eval_set=[(Z_fit, y_fit), (Z_chk, y_chk)], verbose=False)
        ev = booster.evals_result()
        curves[(cut, "XGB")] = (np.array(ev["validation_0"]["logloss"]),
                                np.array(ev["validation_1"]["logloss"]))

    # 4. results files
    summary = {}
    for (cut, name, setting), r in runs.items():
        entry = {k: clean(v) for k, v in r["scores"].items()}          # f1, specificity first
        entry["settings"] = r["settings"]
        entry["importances"] = r["importances"]
        entry["mistake_groups_masked"] = r["mistake_groups_masked"]
        entry["run"] = {"cut": cut, "model": name, "setting": setting}
        summary[f"{cut} | {name} | {setting}"] = entry
    summary["study"] = {
        "data": args.data.name, "seed": SEED, "rows_raw": n_raw, "rows_after_exact_repeat_drop": len(df),
        "duplicates": "exact repeats of the stored Excel rows, dropped before tidying the cells",
        "cuts_test_share": CUTS, "curve_check_share_of_training": CURVE_FRACTION,
        "pipeline": ["zeros in glucose, blood_pressure, skin_thickness, insulin, bmi -> blank",
                     f"age outside {AGE_RANGE[0]}-{AGE_RANGE[1]} -> blank",
                     "missingness flags (KNNImputer add_indicator)",
                     "KNNImputer(n_neighbors=7, weights='uniform')", "MinMaxScaler"],
        "tuning": {"cv": f"StratifiedKFold({CV_FOLDS}, shuffle, seed {SEED})", "refit": "roc_auc",
                   "grids": {m: {k.replace('model__', ''): v for k, v in g.items()} for m, g in GRIDS.items()}},
        "fixed_weights": "RF class_weight=None, XGB scale_pos_weight=1, KNN weights='uniform'",
        "threads": "n_jobs=1 everywhere, XGB nthread=1, BLAS/OpenMP threads=1",
        "threshold": THRESHOLD, "importance": f"permutation on test rows, ROC-AUC, {PERM_REPEATS} repeats",
        "mistake_groups": "medians of masked readings (blanked, not imputed) per confusion group",
    }
    with open(out_dir / "results_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    flat = pd.DataFrame([{**r["run"], **{k: v for k, v in r.items()
                                        if not isinstance(v, dict)}}
                         for k, r in summary.items() if k != "study"])
    flat.to_csv(out_dir / "results_summary.csv", index=False)

    # 5. charts
    chart_class_balance(y, chart_dir)
    chart_outcome_boxes(plot_df, chart_dir)
    chart_pearson(plot_df, chart_dir)
    chart_positive_rates(plot_df, chart_dir)
    chart_confusion(runs, chart_dir)
    chart_tree_curves(curves, chart_dir)
    chart_round_curves(curves, chart_dir)
    chart_importance(runs, chart_dir)
    best_key = max((k for k in runs if k[2] == "tuned"), key=lambda k: runs[k]["scores"]["f1"])
    b = runs[best_key]
    chart_mistakes(b["_X_te_masked"], b["_y_te"], b["_p"],
                   f"tuned {best_key[1]} on the {best_key[0]} test rows (best tuned F1)", chart_dir)

    print(f"\nsaved {out_dir / 'results_summary.json'}, results_summary.csv and {len(list(chart_dir.glob('*.png')))} charts in {chart_dir}")


if __name__ == "__main__":
    main()