

import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ── Path setup: must happen before any project imports ───────────────────────
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
# ─────────────────────────────────────────────────────────────────────────────

import joblib                   # noqa: E402
import pandas as pd             # noqa: E402

from config.config import (     # noqa: E402
    MODEL_DIR, REPORT_DIR, FIG_DIR,
    LR_FAST_GRID, RF_FAST_GRID,
    LR_RANDOM_SEARCH_DIST, RF_RANDOM_SEARCH_DIST,
)
from src.data.loader import load_dataset                         # noqa: E402
from src.data.preprocessor import (                              # noqa: E402
    split_features_target,
    make_train_test_split,
    get_eda_summary,
    print_eda_report,
)
from src.models.model_factory import build_pipeline, get_param_grid   # noqa: E402
from src.models.random_forest import get_feature_importances          # noqa: E402
from src.evaluation.evaluator import (                                # noqa: E402
    run_cv_baseline,
    run_grid_search,
    run_randomized_search,
    evaluate_on_test,
    save_results,
    print_full_report,
    print_comparison_table,
)
from src.visualization.plotter import (                               # noqa: E402
    plot_class_distribution,
    plot_amount_distribution,
    plot_top_feature_distributions,
    plot_correlation_heatmap,
    plot_cv_baseline_comparison,
    plot_cv_fold_stability,
    plot_test_comparison,
    plot_confusion_matrices,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_feature_importance,
    plot_gridsearch_heatmap,
)
from src.utils.logger import get_logger                               # noqa: E402

log = get_logger("main")

MODEL_NAMES = ["logistic_regression", "random_forest"]
DIV = "=" * 60


def main():
    wall_start = time.perf_counter()

    # Create output directories
    for d in [MODEL_DIR, REPORT_DIR, FIG_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    # STEP 1 - Load dataset
    print(f"\n{DIV}\n  STEP 1  -  Load Dataset\n{DIV}")
    df = load_dataset(synthetic_fallback=True)

    # STEP 2 - EDA
    print(f"\n{DIV}\n  STEP 2  -  Exploratory Data Analysis\n{DIV}")
    summary = get_eda_summary(df)
    print_eda_report(summary)

    log.info("Generating EDA figures ...")
    plot_class_distribution(df["Class"])
    plot_amount_distribution(df)
    plot_top_feature_distributions(df)
    plot_correlation_heatmap(df)
    log.info("EDA figures saved -> %s", FIG_DIR)

    # STEP 3 - Train / Test Split
    print(f"\n{DIV}\n  STEP 3  -  Train / Test Split (stratified 80/20)\n{DIV}")
    X, y                             = split_features_target(df)
    X_train, X_test, y_train, y_test = make_train_test_split(X, y)
    feature_names                    = X.columns.tolist()

    # STEP 4 - Training loop
    baseline_results = []   # list of CV result dicts
    gs_objects       = {}   # model_name -> fitted GridSearchCV
    rs_objects       = {}   # model_name -> fitted RandomizedSearchCV
    test_results     = []   # list of test evaluation dicts
    all_fi           = {}   # model_name -> ranked feature importance list

    fast_grids = {
        "logistic_regression": LR_FAST_GRID,
        "random_forest":       RF_FAST_GRID,
    }
    rs_dists = {
        "logistic_regression": LR_RANDOM_SEARCH_DIST,
        "random_forest":       RF_RANDOM_SEARCH_DIST,
    }

    for model_name in MODEL_NAMES:
        print(f"\n{DIV}\n  MODEL: {model_name.upper().replace('_', ' ')}\n{DIV}")

        pipeline = build_pipeline(model_name)

        # 4b. CV baseline
        print(f"\n  [4b] 5-Fold CV Baseline ...")
        baseline = run_cv_baseline(pipeline, X_train, y_train, model_name)
        baseline_results.append(baseline)

        # 4c. Grid Search
        print(f"\n  [4c] Exhaustive Grid Search ...")
        gs = run_grid_search(
            pipeline, fast_grids[model_name], X_train, y_train, model_name
        )
        gs_objects[model_name] = gs

        # 4d. Randomized Search
        print(f"\n  [4d] Randomized Search (n_iter=6) ...")
        rs = run_randomized_search(
            pipeline, rs_dists[model_name],
            X_train, y_train, model_name, n_iter=6
        )
        rs_objects[model_name] = rs

        # 4e. Test evaluation
        print(f"\n  [4e] Test Set Evaluation ...")
        result = evaluate_on_test(
            gs.best_estimator_, X_test, y_test, model_name
        )
        test_results.append(result)

        # 4f. Feature importances (RF only)
        if model_name == "random_forest":
            ranked = get_feature_importances(gs.best_estimator_, feature_names)
            all_fi[model_name] = ranked
            log.info("Top-5 features: %s",
                     [(f, round(i, 4)) for f, i in ranked[:5]])

        # 4g. Save best model
        model_path = MODEL_DIR / f"{model_name}_best.joblib"
        joblib.dump(gs.best_estimator_, model_path)
        log.info("Saved model -> %s", model_path.name)

    # Grid Search vs Randomized Search comparison table
    print(f"\n{DIV}\n  Grid Search vs Randomized Search - CV F1\n{DIV}")
    cmp_rows = []
    for mn in MODEL_NAMES:
        cmp_rows.append({
            "Model":           mn.replace("_", " ").title(),
            "Grid_Search_F1":  round(gs_objects[mn].best_score_, 4),
            "Randomized_F1":   round(rs_objects[mn].best_score_, 4),
            "Difference":      round(
                gs_objects[mn].best_score_ - rs_objects[mn].best_score_, 4),
        })
    cmp_df = pd.DataFrame(cmp_rows).set_index("Model")
    print(cmp_df.to_string())
    cmp_df.to_csv(REPORT_DIR / "table09_search_comparison.csv")

    # STEP 5 - Figures
    print(f"\n{DIV}\n  STEP 5  -  Generating All Figures\n{DIV}")
    plot_cv_baseline_comparison(baseline_results)
    plot_cv_fold_stability(baseline_results)
    plot_test_comparison(test_results)
    plot_confusion_matrices(test_results, y_test)
    plot_precision_recall_curves(test_results, y_test)
    plot_roc_curves(test_results, y_test)
    for mn, gs in gs_objects.items():
        plot_gridsearch_heatmap(gs, mn)
    for mn, ranked in all_fi.items():
        plot_feature_importance(ranked, mn)
    log.info("All figures saved -> %s", FIG_DIR)

    # STEP 6 - Save tables
    print(f"\n{DIV}\n  STEP 6  -  Saving Result Tables\n{DIV}")
    save_results(baseline_results, gs_objects, test_results,
                 feature_importances=all_fi)

    # STEP 7 - Final console output
    print(f"\n{DIV}\n  STEP 7  -  Final Results\n{DIV}")
    print_full_report(test_results)
    print_comparison_table(test_results)

    # Summary
    figures  = sorted(FIG_DIR.glob("*.png"))
    reports  = sorted(
        list(REPORT_DIR.glob("*.csv")) + list(REPORT_DIR.glob("*.txt"))
    )
    models   = sorted(MODEL_DIR.glob("*.joblib"))
    elapsed  = time.perf_counter() - wall_start

    print(f"\n{DIV}")
    print("  OUTPUT SUMMARY")
    print(DIV)
    print(f"  Figures  ({len(figures)})  ->  {FIG_DIR}")
    for f in figures:
        print(f"    {f.name}")
    print(f"\n  Reports  ({len(reports)})  ->  {REPORT_DIR}")
    for r in reports:
        print(f"    {r.name}")
    print(f"\n  Models   ({len(models)})  ->  {MODEL_DIR}")
    for m in models:
        print(f"    {m.name}")
    print(f"\n  Total runtime: {elapsed:.1f}s")
    print(DIV)


if __name__ == "__main__":
    main()
