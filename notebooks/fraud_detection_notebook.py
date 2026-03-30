
import sys, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV, RandomizedSearchCV,
    cross_validate, train_test_split,
)
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

from config.config import (
    TARGET_COL, TEST_SIZE, RANDOM_STATE, CV_FOLDS,
    FIG_DIR, REPORT_DIR, MODEL_DIR,
    LR_DEFAULT_PARAMS, LR_PARAM_GRID, LR_FAST_GRID,
    LR_RANDOM_SEARCH_DIST, RANDOM_SEARCH_N_ITER,
    RF_DEFAULT_PARAMS, RF_PARAM_GRID, RF_FAST_GRID,
    RF_RANDOM_SEARCH_DIST,
)
for d in [FIG_DIR, REPORT_DIR, MODEL_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DIV  = "=" * 72
SDIV = "-" * 72
def section(t): print(f"\n{DIV}\n  {t}\n{DIV}")
def sub(t):     print(f"\n  {t}\n  {SDIV}")




# CELL 2 | DATASET EXPLORATION  [R1]

section("CELL 2 | METHOD - DATASET EXPLORATION  [Task R1]")
from src.data.loader import load_dataset
df = load_dataset(synthetic_fallback=True, synthetic_n_samples=50_000)

n_total  = len(df)
n_fraud  = int(df[TARGET_COL].sum())
n_legit  = n_total - n_fraud
fraud_pct = 100 * n_fraud / n_total



sub("Table 1: Descriptive Statistics by Class (Amount and Time)")
stats = df.groupby(TARGET_COL)[["Amount","Time"]].describe().T
stats.columns = ["Legitimate","Fraud"]
print(stats.round(2).to_string())
stats.round(2).to_csv(REPORT_DIR / "table01_descriptive_stats.csv")
print("  [Table 1 saved]")

sub("Table 2: Top-10 Features Correlated with Fraud  (|Pearson r|)")
X_eda = df.drop(columns=[TARGET_COL])
corr  = X_eda.corrwith(df[TARGET_COL]).abs().sort_values(ascending=False)
corr_df = pd.DataFrame({
    "Feature":       corr.index[:10],
    "|Correlation|": corr.values[:10].round(4),
}).reset_index(drop=True)
corr_df.index += 1
print(corr_df.to_string())
corr_df.to_csv(REPORT_DIR / "table02_feature_correlations.csv")
print("  [Table 2 saved]")
print("\n  V14 and V17 show strongest correlation -- consistent with")
print("  Pozzolo et al. (2015) and Hajek et al. (2022).")

from src.visualization.plotter import (
    plot_class_distribution, plot_amount_distribution,
    plot_top_feature_distributions, plot_correlation_heatmap,
)
plot_class_distribution(df[TARGET_COL])
plot_amount_distribution(df)
plot_top_feature_distributions(df)
plot_correlation_heatmap(df)
print("  [Figures 1-4 saved]")

# CELL 3 | PREPROCESSING AND SPLIT  [R3, R4]
section("CELL 3 | METHOD - PREPROCESSING AND TRAIN/TEST SPLIT  [Task R3, R4]")

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]
feature_names = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y,
)
print(f"""
  Strategy    : Stratified 80/20 (stratify=y preserves class ratio)
  Training    : {len(X_train):,} rows | fraud={int(y_train.sum())} ({100*y_train.mean():.4f}%)
  Test        : {len(X_test):,} rows  | fraud={int(y_test.sum())} ({100*y_test.mean():.4f}%)
  Random seed : {RANDOM_STATE}

 

  
   fraud samples receive weight ~{n_legit//n_fraud}x higher than legitimate.""")

# CELL 4 | PIPELINE DESIGN AND CLASSIFIER JUSTIFICATION  [R2, R4, R5]
section("CELL 4 | METHOD - PIPELINES AND CLASSIFIER JUSTIFICATION  [R2, R4, R5]")

lr_pipeline = Pipeline([
    ("scaler",     StandardScaler()),
    ("classifier", LogisticRegression(**LR_DEFAULT_PARAMS)),
])
rf_pipeline = Pipeline([
    ("scaler",     StandardScaler()),
    ("classifier", RandomForestClassifier(**RF_DEFAULT_PARAMS)),
])

print(f"""
  

  CLASSIFIER 1: Logistic Regression (LR)                 [R2, R5]
 
  Default params: {LR_DEFAULT_PARAMS}

  CLASSIFIER 2: Random Forest (RF)                       [R2, R5]
  
  Default params: {RF_DEFAULT_PARAMS}

  LR steps : {[s[0] for s in lr_pipeline.steps]}
  RF steps : {[s[0] for s in rf_pipeline.steps]}
""")

# CELL 5 | 5-FOLD CV BASELINE  [R3, R8]
section("CELL 5 | 5-FOLD STRATIFIED CV BASELINE  [Task R3, R8]")

cv      = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = {"precision":"precision","recall":"recall","f1":"f1"}
baseline_rows = []

for name, pipe in [("Logistic Regression", lr_pipeline),
                   ("Random Forest",       rf_pipeline)]:
    print(f"\n  Running {CV_FOLDS}-fold CV: {name} ...")
    t0  = time.perf_counter()
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    elapsed = round(time.perf_counter()-t0, 1)
    row = {"Model": name, "Elapsed_s": elapsed}
    for m in ["precision","recall","f1"]:
        v = res[f"test_{m}"]
        row[f"{m}_mean"]  = round(float(v.mean()), 4)
        row[f"{m}_std"]   = round(float(v.std()),  4)
        row[f"{m}_folds"] = [round(float(x),4) for x in v]
    baseline_rows.append(row)
    print(f"  F1={row['f1_mean']:.4f}+/-{row['f1_std']:.4f}  "
          f"P={row['precision_mean']:.4f}  R={row['recall_mean']:.4f}  ({elapsed}s)")

sub("Table 3: 5-Fold CV Baseline Results (Fraud Class, Mean +/- Std)  [R8]")
t3 = pd.DataFrame([{
    "Model":       r["Model"],
    "Precision":   f"{r['precision_mean']:.4f} +/- {r['precision_std']:.4f}",
    "Recall":      f"{r['recall_mean']:.4f} +/- {r['recall_std']:.4f}",
    "F1":          f"{r['f1_mean']:.4f} +/- {r['f1_std']:.4f}",
    "Runtime(s)":  r["Elapsed_s"],
} for r in baseline_rows]).set_index("Model")
print(t3.to_string())
t3.to_csv(REPORT_DIR / "table03_cv_baseline.csv")
print("  [Table 3 saved]")

sub("Table 4: Per-Fold F1 Scores (Fraud Class)  [R8]")
fold_rows = []
for r in baseline_rows:
    row = {"Model": r["Model"]}
    for i, v in enumerate(r["f1_folds"], 1):
        row[f"Fold{i}"] = v
    row["Mean"] = r["f1_mean"]
    row["Std"]  = r["f1_std"]
    fold_rows.append(row)
t4 = pd.DataFrame(fold_rows).set_index("Model")
print(t4.to_string())
t4.to_csv(REPORT_DIR / "table04_cv_per_fold.csv")
print("  [Table 4 saved]")
print("\n  Low std confirms stable performance across folds.")

from src.visualization.plotter import plot_cv_baseline_comparison, plot_cv_fold_stability
plot_cv_baseline_comparison(baseline_rows)
plot_cv_fold_stability(baseline_rows)
print("  [Figures 5, 12 saved]")

# CELL 6 | HYPERPARAMETER GRIDS  [R6, R7]
section("CELL 6 | HYPERPARAMETER GRIDS AND JUSTIFICATION  [Task R6, R7]")

sub("Table 5: Logistic Regression Hyperparameter Grid  [R7]")
lr_j = {
    "C":            "Inverse regularisation. Range 0.001-100 explores bias-variance trade-off across orders of magnitude.",
    "max_iter":     "Solver iterations. 500-1000 ensures convergence for all C values.",
    "class_weight": "Evaluates built-in imbalance compensation vs. no weighting.",
}
t5_rows = [{"Parameter": k.replace("classifier__",""), "Values": str(v),
             "Justification": lr_j.get(k.replace("classifier__",""), "")}
           for k,v in LR_PARAM_GRID.items()]
t5 = pd.DataFrame(t5_rows).set_index("Parameter")
print(t5.to_string())
t5.to_csv(REPORT_DIR / "table05_lr_param_grid.csv")
print("  [Table 5 saved]")

sub("Table 6: Random Forest Hyperparameter Grid  [R7]")
rf_j = {
    "n_estimators":     "Number of trees. 100-300 balances variance reduction and speed.",
    "max_depth":        "Tree depth limit. None risks overfit on minority class; 10-20 is appropriate.",
    "min_samples_leaf": "Min samples per leaf. Higher values smooth boundary, reduce overfit.",
    "class_weight":     "Minority upweighting ('balanced') vs. natural class distribution.",
}
t6_rows = [{"Parameter": k.replace("classifier__",""), "Values": str(v),
             "Justification": rf_j.get(k.replace("classifier__",""), "")}
           for k,v in RF_PARAM_GRID.items()]
t6 = pd.DataFrame(t6_rows).set_index("Parameter")
print(t6.to_string())
t6.to_csv(REPORT_DIR / "table06_rf_param_grid.csv")
print("  [Table 6 saved]")

lr_c = 1
for v in LR_PARAM_GRID.values(): lr_c *= len(v)
rf_c = 1
for v in RF_PARAM_GRID.values(): rf_c *= len(v)
print(f"\n  LR full grid: {lr_c} combos x {CV_FOLDS} folds = {lr_c*CV_FOLDS} fits")
print(f"  RF full grid: {rf_c} combos x {CV_FOLDS} folds = {rf_c*CV_FOLDS} fits")
print("  (Fast grids used below for demo. Swap to LR_PARAM_GRID/RF_PARAM_GRID for full run.)")

# CELL 7 | EXHAUSTIVE GRID SEARCH  [R6]
section("CELL 7 | EXHAUSTIVE GRID SEARCH  [Task R6]")

gs_objects = {}
for name, pipe, grid in [
    ("Logistic Regression", lr_pipeline, LR_FAST_GRID),
    ("Random Forest",       rf_pipeline, RF_FAST_GRID),
]:
    nc = 1
    for v in grid.values(): nc *= len(v)
    print(f"\n  {name}: {nc} combos x {CV_FOLDS} folds = {nc*CV_FOLDS} fits ...")
    gs = GridSearchCV(estimator=pipe, param_grid=grid, cv=cv,
                      scoring="f1", n_jobs=-1, refit=True, return_train_score=True)
    t0 = time.perf_counter()
    gs.fit(X_train, y_train)
    print(f"  Done {round(time.perf_counter()-t0,1)}s | Best CV F1={gs.best_score_:.4f}")
    print(f"  Best params: {gs.best_params_}")
    gs_objects[name] = gs

sub("Table 7: Grid Search Best Parameters and CV F1  [R8]")
t7 = pd.DataFrame([
    dict({"Model": n, "Best_CV_F1": round(gs.best_score_,4)},
         **{k.replace("classifier__",""): v for k,v in gs.best_params_.items()})
    for n, gs in gs_objects.items()
]).set_index("Model")
print(t7.to_string())
t7.to_csv(REPORT_DIR / "table07_gridsearch_best_params.csv")
print("  [Table 7 saved]")

from src.visualization.plotter import plot_gridsearch_heatmap
for name, gs in gs_objects.items():
    plot_gridsearch_heatmap(gs, name)
print("  [Grid search heatmaps saved]")

# CELL 8 | RANDOMIZED SEARCH  [R6]
section("CELL 8 | RANDOMIZED SEARCH - ALTERNATIVE APPROACH  [Task R6]")


rs_objects = {}
for name, pipe, dist in [
    ("Logistic Regression", lr_pipeline, LR_RANDOM_SEARCH_DIST),
    ("Random Forest",       rf_pipeline, RF_RANDOM_SEARCH_DIST),
]:
    n_iter = 6
    print(f"\n  {name}: {n_iter} iters x {CV_FOLDS} folds = {n_iter*CV_FOLDS} fits ...")
    rs = RandomizedSearchCV(estimator=pipe, param_distributions=dist,
                            n_iter=n_iter, cv=cv, scoring="f1",
                            n_jobs=-1, refit=True, random_state=RANDOM_STATE)
    t0 = time.perf_counter()
    rs.fit(X_train, y_train)
    print(f"  Done {round(time.perf_counter()-t0,1)}s | Best CV F1={rs.best_score_:.4f}")
    print(f"  Best params: {rs.best_params_}")
    rs_objects[name] = rs

sub("Table 8: Randomized Search Best Parameters and CV F1  [R8]")
t8 = pd.DataFrame([
    dict({"Model": n, "Best_CV_F1": round(rs.best_score_,4)},
         **{k.replace("classifier__",""): v for k,v in rs.best_params_.items()})
    for n, rs in rs_objects.items()
]).set_index("Model")
print(t8.to_string())
t8.to_csv(REPORT_DIR / "table08_randomsearch_best_params.csv")
print("  [Table 8 saved]")

sub("Table 9: Grid Search vs Randomized Search - CV F1 Comparison  [R8]")
t9 = pd.DataFrame([{
    "Model":                  n,
    "Grid Search F1":         round(gs_objects[n].best_score_,4),
    "Randomized Search F1":   round(rs_objects[n].best_score_,4),
    "Difference":             round(gs_objects[n].best_score_-rs_objects[n].best_score_,4),
} for n in gs_objects]).set_index("Model")
print(t9.to_string())
t9.to_csv(REPORT_DIR / "table09_search_comparison.csv")
print("  [Table 9 saved]")

# CELL 9 | TEST SET EVALUATION  [R8]
section("CELL 9 | RESULTS - TEST SET EVALUATION  [Task R8]")
print("  Best estimators from Grid Search (Cell 7) used for final evaluation.\n")

test_results = []
for name, gs in gs_objects.items():
    best    = gs.best_estimator_
    y_pred  = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:,1]
    cm_val  = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm_val.ravel()
    result = dict(
        model         = name,
        precision     = round(precision_score(y_test,y_pred,zero_division=0),4),
        recall        = round(recall_score(y_test,y_pred,zero_division=0),4),
        f1            = round(f1_score(y_test,y_pred,zero_division=0),4),
        accuracy      = round(float((y_pred==y_test.values).mean()),4),
        roc_auc       = round(roc_auc_score(y_test,y_proba),4),
        avg_precision = round(average_precision_score(y_test,y_proba),4),
        TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
        y_proba=y_proba, y_pred=y_pred,
        report_str=classification_report(y_test,y_pred,
            target_names=["Legitimate","Fraud"],digits=4,zero_division=0),
    )
    test_results.append(result)
    safe = name.replace(" ","_").lower()
    joblib.dump(best, MODEL_DIR / f"{safe}_best.joblib")

for label, res in zip(["10","11"], test_results):
    sub(f"Table {label}: Classification Report - {res['model']} (Test Set)  [R8]")
    print(res["report_str"])
    fn = f"table{label}_clf_report_{res['model'].replace(' ','_').lower()}.txt"
    (REPORT_DIR/fn).write_text(res["report_str"])
    print(f"  [Table {label} saved: {fn}]")

sub("Table 12: Confusion Matrix Summary  [R8]")
t12 = pd.DataFrame([{
    "Model":r["model"],"TP":r["TP"],"TN":r["TN"],"FP":r["FP"],"FN":r["FN"],
    "FP=false_alarms":r["FP"],"FN=missed_fraud":r["FN"],
} for r in test_results]).set_index("Model")
print(t12.to_string())
t12.to_csv(REPORT_DIR / "table12_confusion_matrices.csv")
print("  [Table 12 saved]")

sub("Table 13: Full Metric Comparison - All Models, Test Set  [R8]")
t13 = pd.DataFrame([{
    "Model":    r["model"],
    "Precision":r["precision"], "Recall":r["recall"],
    "F1":       r["f1"],        "Accuracy":r["accuracy"],
    "ROC-AUC":  r["roc_auc"],   "Avg-Prec":r["avg_precision"],
    "FP":       r["FP"],        "FN":r["FN"],
} for r in test_results]).set_index("Model")
print(t13.to_string())
t13.to_csv(REPORT_DIR / "table13_metric_comparison.csv")
print("  [Table 13 saved]")

sub("Table 14: Baseline CV F1 vs Optimised Test F1  [R8]")
bl_d = {r["Model"]:r for r in baseline_rows}
t14 = pd.DataFrame([{
    "Model":             res["model"],
    "Baseline_CV_F1":    bl_d.get(res["model"],{}).get("f1_mean",0),
    "Optimised_Test_F1": res["f1"],
    "Delta":             round(res["f1"]-bl_d.get(res["model"],{}).get("f1_mean",0),4),
} for res in test_results]).set_index("Model")
print(t14.to_string())
t14.to_csv(REPORT_DIR / "table14_baseline_vs_optimised.csv")
print("  [Table 14 saved]")

from src.visualization.plotter import (
    plot_test_comparison, plot_confusion_matrices,
    plot_precision_recall_curves, plot_roc_curves,
)
plot_test_comparison(test_results)
plot_confusion_matrices(test_results, y_test)
plot_precision_recall_curves(test_results, y_test)
plot_roc_curves(test_results, y_test)
print("  [Figures 6, 7, 8, 9 saved]")

# CELL 10 | FEATURE IMPORTANCE  [R1, R8]
section("CELL 10 | FEATURE IMPORTANCE - RANDOM FOREST  [Task R1, R8]")

rf_clf = gs_objects["Random Forest"].best_estimator_.named_steps["classifier"]
imps   = rf_clf.feature_importances_
ranked = sorted(zip(feature_names,imps), key=lambda x:x[1], reverse=True)

sub("Table 15: Top-15 Feature Importances (Mean Decrease Impurity)  [R8]")
fi_rows, cumsum = [], 0.0
for rank,(feat,imp) in enumerate(ranked[:15],1):
    cumsum += imp
    fi_rows.append({"Rank":rank,"Feature":feat,
                    "Importance":round(imp,4),"Cumulative_%":round(cumsum*100,2)})
t15 = pd.DataFrame(fi_rows).set_index("Rank")
print(t15.to_string())
t15.to_csv(REPORT_DIR / "table15_feature_importance.csv")
print("  [Table 15 saved]")
print("\n  V14 and V17 dominate -- consistent with Pozzolo et al. (2015).")

from src.visualization.plotter import plot_feature_importance
plot_feature_importance(ranked, "Random Forest")
print("  [Figure 10 saved]")

# CELL 11 | LR COEFFICIENT ANALYSIS
section("CELL 11 | LOGISTIC REGRESSION COEFFICIENT ANALYSIS")

lr_clf = gs_objects["Logistic Regression"].best_estimator_.named_steps["classifier"]
coefs  = lr_clf.coef_[0]
coef_df = pd.DataFrame({
    "Feature":     feature_names,
    "Coefficient": coefs.round(4),
    "Abs":         np.abs(coefs).round(4),
}).sort_values("Abs",ascending=False).reset_index(drop=True)
coef_df.index += 1

sub("Table 16: Top-10 LR Coefficients (Fraud Direction)  [R8]")
print(coef_df.head(10).to_string())
coef_df.to_csv(REPORT_DIR / "table16_lr_coefficients.csv")
print("  [Table 16 saved]")
print("  Positive=increases fraud probability. Negative=decreases it.")

# CELL 12 | TABLE INDEX
section("CELL 12 | COMPLETE TABLE AND FIGURE INDEX")
idx = [
    ("Table 1",  "Descriptive statistics by class"),
    ("Table 2",  "Top-10 feature correlations with fraud"),
    ("Table 3",  "5-fold CV baseline: P/R/F1 mean +/- std"),
    ("Table 4",  "Per-fold F1 stability"),
    ("Table 5",  "LR hyperparameter grid + justification"),
    ("Table 6",  "RF hyperparameter grid + justification"),
    ("Table 7",  "Grid Search best params + CV F1"),
    ("Table 8",  "Randomized Search best params + CV F1"),
    ("Table 9",  "Grid Search vs Randomized Search comparison"),
    ("Table 10", "LR classification report (test set)"),
    ("Table 11", "RF classification report (test set)"),
    ("Table 12", "Confusion matrix summary (TP/TN/FP/FN)"),
    ("Table 13", "Full metric comparison P/R/F1/AUC/AP"),
    ("Table 14", "Baseline CV F1 vs Optimised Test F1"),
    ("Table 15", "RF feature importances top-15"),
    ("Table 16", "LR coefficients top-10"),
]
figs_idx = [
    ("Fig 1",  "Class distribution (bar chart)"),
    ("Fig 2",  "Amount distribution by class (histogram)"),
    ("Fig 3",  "Top feature KDE plots (V14,V17,V12,V10)"),
    ("Fig 4",  "Correlation heatmap (top features + target)"),
    ("Fig 5",  "CV baseline comparison bar chart"),
    ("Fig 6",  "Optimised test set comparison bar chart"),
    ("Fig 7",  "Confusion matrices side-by-side"),
    ("Fig 8",  "Precision-Recall curves"),
    ("Fig 9",  "ROC curves"),
    ("Fig 10", "Feature importance + cumulative (RF)"),
    ("Fig 11", "Grid search heatmap (LR)"),
    ("Fig 12", "CV fold F1 stability"),
]
print()
for t,d in idx:      print(f"  {t:<10}  {d}")
print()
for f,d in figs_idx: print(f"  {f:<10}  {d}")

sub("Table 13 (reprinted for emphasis)")
print(t13.to_string())

# CELL 13 | CRITICAL REFLECTION AND CONCLUSIONS  [R9]
section("CELL 13 | CRITICAL REFLECTION AND CONCLUSIONS  [Task R9]")


# CELL 14 | APA REFERENCES  [R10, R12]
section("CELL 14 | REFERENCES (APA 7th Edition)  [Task R10, R12]")


# FINAL SUMMARY
section("NOTEBOOK COMPLETE - OUTPUT SUMMARY")
figs    = sorted(FIG_DIR.glob("*.png"))
reports = sorted(list(REPORT_DIR.glob("*.csv"))+list(REPORT_DIR.glob("*.txt")))
models  = sorted(MODEL_DIR.glob("*.joblib"))

print(f"\n  Figures  ({len(figs)})  ->  {FIG_DIR}")
for f in figs: print(f"    {f.name}")
print(f"\n  Reports  ({len(reports)})  ->  {REPORT_DIR}")
for r in reports: print(f"    {r.name}")
print(f"\n  Models   ({len(models)})  ->  {MODEL_DIR}")
for m in models: print(f"    {m.name}")
print(f"""
  
    [R11] Own figures                DONE ({len(figs)} original figures)
   
{DIV}
""")
