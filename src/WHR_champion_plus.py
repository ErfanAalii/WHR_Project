# WHR_champion_plus_tuned.py
"""
WHR - Champion Pipeline (Tuned + Stacking)
- Detects available 'Explained by:' features in the Excel and uses them (safe to missing columns).
- Robust preprocessing (impute, scale), optional polynomial expansion (only if feature count small).
- SelectKBest to avoid explosion after expansion.
- Baseline models (RF, XGB, LGBM) are trained with CV.
- RandomizedSearchCV tuning for RF, XGB, LGBM on training partition (years < 2024).
- StackingRegressor built from tuned models + meta-regressor.
- Final comparison printed and saved; models dumped to disk.
- Suppresses verbose LightGBM/XGBoost logs to keep console clean.
"""
import argparse
import os
import warnings
from pprint import pprint
from typing import List, Tuple, Dict

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import xgboost as xgb
import lightgbm as lgb

from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# CONFIG
RANDOM_STATE = 42
YEAR_TRAIN_START = 2019
YEAR_TRAIN_CUTOFF = 2024
N_JOBS = -1
CV_FOLDS = 5
N_ITER_SEARCH = 30   # number of iterations for RandomizedSearchCV (adjustable)
DPI = 150

# keep console less noisy
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"

sns.set_style("whitegrid")


# ------------------------------
# Helpers
# ------------------------------
def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    df = pd.read_excel(path)
    print("\n--- FIRST LOOK: head + shape + cols ---")
    print(df.head(10))
    # print df.tail for look what we have in dataset
    print(df.tail())
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("END OF FIRST LOOK\n" + "*" * 28)
    return df


def detect_features(df: pd.DataFrame) -> List[str]:
    """
    Detect available 'Explained by:' features and map to short names.
    Keeps only the features that exist in the sheet.
    """
    mapping = {
        'Explained by: Log GDP per capita': 'Log_GDP',
        'Explained by: Social support': 'Social_support',
        'Explained by: Healthy life expectancy': 'Life_expectancy',
        'Explained by: Freedom to make life choices': 'Freedom',
        'Explained by: Generosity': 'Generosity',
        'Explained by: Perceptions of corruption': 'Perceptions_of_corruption'
    }
    available = []
    for long_name, short in mapping.items():
        if long_name in df.columns:
            available.append((long_name, short))
    if not available:
        raise KeyError("No expected 'Explained by:' columns were found in the file.")
    # return short names but keep mapping to original for selection
    print("\nDetected features in dataset:")
    pprint([f"{short} <- {long}" for long, short in available])
    return [ (long, short) for long, short in available ]


def prepare_df(df: pd.DataFrame, year_train_start: int = 2019, year_train_cutoff: int = 2023) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Rename selected columns, filter years, and return train/test splits (X_train,y_train,X_test,y_test).
    We'll create a data frame with standardized column names.
    """
    # detect features mapping
    mapping_list = detect_features(df)
    mapping = {long: short for long, short in mapping_list}
    df = df.rename(columns=mapping)

    # standardize required columns
    # 'Ladder score' -> Ladder_score
    if 'Ladder score' not in df.columns:
        raise KeyError("'Ladder score' column not found.")
    df = df.rename(columns={'Ladder score': 'Ladder_score', 'Country name': 'Country'})

    # Filter to years available around 2015-2024; keep records with Year
    if 'Year' not in df.columns:
        raise KeyError("'Year' column not found.")
    # Remove rows missing target
    df = df.dropna(subset=['Ladder_score'])

    # Partition using the provided start and cutoff years
    train_df = df[(df['Year'] >= year_train_start) & (df['Year'] < year_train_cutoff)].copy()

    # Test set is everything from the cutoff year onwards
    test_df = df[df['Year'] >= year_train_cutoff].copy()

    print("\n--- Data Loading and Preparation Summary ---")
    print(df[['Year', 'Country', 'Ladder_score'] + list(mapping.values())].info())

    # feature list: short names
    features = list(mapping.values())

    return train_df, test_df, features


def build_preprocessor(feature_names: List[str], poly_degree: int = 1, select_k: int = None):
    """
    Returns (preprocessor, selector) - ColumnTransformer and SelectKBest if requested.
    Preprocessor pipeline: median imputer -> (poly optional) -> scaler
    """
    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if poly_degree > 1:
        numeric_steps.append(('poly', PolynomialFeatures(degree=poly_degree, include_bias=False)))
    numeric_steps.append(('scaler', StandardScaler()))
    num_pipe = Pipeline(numeric_steps)

    preproc = ColumnTransformer(transformers=[('num', num_pipe, feature_names)], remainder='drop')
    selector = SelectKBest(score_func=f_regression, k=select_k) if select_k is not None else None
    return preproc, selector


def eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        'MAE': mean_absolute_error(y_true, y_pred),
        'MSE': mean_squared_error(y_true, y_pred),
        'R2': r2_score(y_true, y_pred)
    }


def print_eval(name: str, y_true: np.ndarray, y_pred: np.ndarray):
    m = eval_metrics(y_true, y_pred)
    print(f"--- Evaluation for: {name} ---")
    print(f"  R2  : {m['R2']:.4f}")
    print(f"  MAE : {m['MAE']:.4f}")
    print(f"  MSE : {m['MSE']:.4f}")
    print("-" * 40)
    return m


# ------------------------------
# Tuning utilities
# ------------------------------
def randomized_tune(pipeline: Pipeline, param_dist: dict, X, y, n_iter: int = N_ITER_SEARCH) -> Tuple[Pipeline, RandomizedSearchCV]:
    """
    Perform RandomizedSearchCV on pipeline and return best_estimator_ and the search object.
    """
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rnd = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=n_iter,
                             scoring='r2', cv=cv, n_jobs=N_JOBS, random_state=RANDOM_STATE, verbose=1)
    rnd.fit(X, y)
    print("\nBest params:")
    pprint(rnd.best_params_)
    print(f"Best CV R2: {rnd.best_score_:.4f}")
    return rnd.best_estimator_, rnd


# ------------------------------
# Main Execution
# ------------------------------
def run_standard_pipeline(path: str):
    df = load_data(path)
    train_df, test_df, features = prepare_df(df, year_train_start=YEAR_TRAIN_START, year_train_cutoff=YEAR_TRAIN_CUTOFF)

    # use only features that actually exist (prepare_df already created)
    available_features = features
    print("\nFinal set of features to use:", available_features)
    print(f"Train rows: {train_df.shape[0]} | Test rows: {test_df.shape[0]}")

    if train_df.empty or test_df.empty:
        raise ValueError("Train or test partition empty - check Year filtering (we expect train years <2024 and test year ==2024).")

    # If too many features, avoid polynomial expansion
    poly_degree = 2 if len(available_features) <= 5 else 1

    # Build preprocessor to inspect transformed size
    preproc_tmp, _ = build_preprocessor(available_features, poly_degree=poly_degree, select_k=None)
    preproc_tmp.fit(train_df[available_features])
    # transform a small batch to infer transformed columns count
    sample = preproc_tmp.transform(train_df[available_features].iloc[:5])
    n_transformed = sample.shape[1]
    select_k = min(12, max(4, n_transformed))  # keep up to 12 features, at least 4
    print(f"Poly degree: {poly_degree} -> transformed features count ~ {n_transformed}, selecting k={select_k}")

    preproc, selector = build_preprocessor(available_features, poly_degree=poly_degree, select_k=select_k)

    # Create baseline pipelines (without tuning) for quick comparison
    pipelines = {}
    pipelines['Linear'] = Pipeline([('preproc', preproc), ('select', selector), ('model', LinearRegression())])
    pipelines['Ridge'] = Pipeline([('preproc', preproc), ('select', selector), ('model', Ridge(alpha=10, random_state=RANDOM_STATE))])
    pipelines['RandomForest'] = Pipeline([('preproc', preproc), ('select', selector), ('model', RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=N_JOBS))])
    pipelines['XGBoost'] = Pipeline([('preproc', preproc), ('select', selector), ('model', xgb.XGBRegressor(random_state=RANDOM_STATE, verbosity=0, n_jobs=N_JOBS))])
    pipelines['LightGBM'] = Pipeline([('preproc', preproc), ('select', selector), ('model', lgb.LGBMRegressor(random_state=RANDOM_STATE, verbose=-1, n_jobs=N_JOBS))])

    X_train = train_df[available_features]
    y_train = train_df['Ladder_score'].values
    X_test = test_df[available_features]
    y_test = test_df['Ladder_score'].values

    print("\nTraining shapes:", X_train.shape, y_train.shape)
    print("Testing shapes:", X_test.shape, y_test.shape)

    # Baseline CV (quick)
    baseline_results = {}
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    print("\n" + "=" * 30 + " Baseline CV (no tuning) " + "=" * 30)
    for name, pipe in pipelines.items():
        print(f"\nCross-validating baseline: {name}")
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='r2', n_jobs=N_JOBS)
        print(f"  CV R2 mean: {scores.mean():.4f} | std: {scores.std():.4f}")
        # fit on full train for holdout evaluation
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        baseline_results[name] = print_eval(name, y_test, preds)

    # -------------------------
    # Hyperparameter tuning (RandomizedSearch)
    # -------------------------
    print("\n" + "=" * 30 + " Hyperparameter tuning " + "=" * 30)

    tuned_models = {}

    # RandomForest param distribution
    rf_pipe = Pipeline([('preproc', preproc), ('select', selector), ('model', RandomForestRegressor(random_state=RANDOM_STATE))])
    rf_params = {
        'model__n_estimators': [100, 200, 400, 800],
        'model__max_depth': [None, 6, 10, 20],
        'model__min_samples_split': [2, 4, 8],
        'model__min_samples_leaf': [1, 2, 4],
        'model__max_features': ['sqrt', 0.6, 0.8, None]
    }
    best_rf, rf_search = randomized_tune(rf_pipe, rf_params, X_train, y_train, n_iter=min(N_ITER_SEARCH, 24))
    tuned_models['RandomForest'] = best_rf

    # XGBoost param distribution
    xgb_pipe = Pipeline([('preproc', preproc), ('select', selector), ('model', xgb.XGBRegressor(random_state=RANDOM_STATE, verbosity=0, n_jobs=N_JOBS))])
    xgb_params = {
        'model__n_estimators': [100, 200, 400, 800],
        'model__max_depth': [3, 5, 7, 10],
        'model__learning_rate': [0.001, 0.01, 0.05, 0.1],
        'model__subsample': [0.6, 0.8, 1.0],
        'model__colsample_bytree': [0.6, 0.8, 1.0],
        'model__gamma': [0, 0.1, 0.3]
    }
    best_xgb, xgb_search = randomized_tune(xgb_pipe, xgb_params, X_train, y_train, n_iter=min(N_ITER_SEARCH, 30))
    # ensure silent
    best_xgb.named_steps['model'].verbosity = 0
    tuned_models['XGBoost'] = best_xgb

    # LightGBM param distribution
    lgb_pipe = Pipeline([('preproc', preproc), ('select', selector), ('model', lgb.LGBMRegressor(random_state=RANDOM_STATE, verbosity=-1, n_jobs=N_JOBS))])
    lgb_params = {
        'model__n_estimators': [100, 200, 400, 800],
        'model__num_leaves': [15, 31, 63, 127],
        'model__learning_rate': [0.001, 0.01, 0.05, 0.1],
        'model__min_child_samples': [5, 10, 20, 50],
        'model__subsample': [0.6, 0.8, 1.0],
        'model__colsample_bytree': [0.6, 0.8, 1.0]
    }
    best_lgb, lgb_search = randomized_tune(lgb_pipe, lgb_params, X_train, y_train, n_iter=min(N_ITER_SEARCH, 30))
    # make sure lgb silent
    best_lgb.named_steps['model'].verbosity = -1
    tuned_models['LightGBM'] = best_lgb

    # Evaluate tuned models on holdout test
    tuned_results = {}
    print("\n" + "=" * 30 + " Tuned models evaluation on holdout (2024) " + "=" * 30)
    for name, model_pipe in tuned_models.items():
        preds = model_pipe.predict(X_test)
        tuned_results[name] = print_eval(f"Tuned {name}", y_test, preds)

    # -------------------------
    # Stacking (use tuned pipelines as estimators)
    # -------------------------
    print("\n" + "=" * 30 + " Building Stacking Regressor " + "=" * 30)
    estimators = []
    for name, pipe in tuned_models.items():
        # unique short name key
        estimators.append((name, pipe))
    # meta-regressor: small ridge for stability
    stacking = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge(alpha=5),
        n_jobs=N_JOBS,
        passthrough=False,
        cv=KFold(n_splits=min(5, len(X_train)), shuffle=True, random_state=RANDOM_STATE)
    )
    # fit stacking on train
    stacking.fit(X_train, y_train)
    preds_stack = stacking.predict(X_test)
    stack_result = print_eval("StackingRegressor", y_test, preds_stack)

    # -------------------------
    # Compare & save results
    # -------------------------
    results_df = pd.DataFrame({
        **{f"Baseline_{k}": v for k, v in baseline_results.items()},
        **{f"Tuned_{k}": v for k, v in tuned_results.items()},
        "Stacking": stack_result
    }).T
    print("\n" + "=" * 30 + " FINAL COMPARISON " + "=" * 30)
    print(results_df.sort_values('R2', ascending=False))

    # Save CSV summary
    results_df.to_csv("model_performance_tuned_summary.csv")
    print("Saved results to model_performance_tuned_summary.csv")

    # Save best models to disk
    joblib.dump(best_rf, "best_rf_pipeline.joblib")
    joblib.dump(best_xgb, "best_xgb_pipeline.joblib")
    joblib.dump(best_lgb, "best_lgb_pipeline.joblib")
    joblib.dump(stacking, "stacking_pipeline.joblib")
    print("Saved model artifacts: best_rf_pipeline.joblib, best_xgb_pipeline.joblib, best_lgb_pipeline.joblib, stacking_pipeline.joblib")

    # -------------------------
    # Feature importance (permutation) for stacking via underlying preprocessor
    # -------------------------
    try:
        print("\nComputing permutation importance on stacked model (this may take time)...")
        r = permutation_importance(stacking, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=N_JOBS)
        importances = r.importances_mean
        # Get preprocessed feature names:
        # We will attempt to extract the preprocessor from one of the tuned pipelines
        preproc_obj = best_rf.named_steps['preproc']
        # attempt to get transformed names if poly exists
        # simplest fallback: use available_features names
        names = []
        if hasattr(preproc_obj.named_transformers_['num'], 'named_steps'):
            # try to get PolynomialFeatures names if present
            pipe_steps = preproc_obj.named_transformers_['num'].steps
            poly = None
            for nm, st in pipe_steps:
                if nm == 'poly':
                    poly = st
            if poly is not None:
                try:
                    names = list(poly.get_feature_names_out(available_features))
                except Exception:
                    names = available_features
            else:
                names = available_features
        else:
            names = available_features

        # If selector used, apply mask
        sel = best_rf.named_steps.get('select', None)
        if sel is not None:
            mask = sel.get_support()
            final_names = [n for n, m in zip(names, mask) if m]
        else:
            final_names = names

        fi_df = pd.DataFrame({'feature': final_names, 'perm_importance': importances})
        fi_df = fi_df.sort_values('perm_importance', ascending=False)
        print("\nPermutation importance (top):\n", fi_df.head(10))

        # plot
        plt.figure(figsize=(8, max(4, len(fi_df.head(10))*0.6)), dpi=DPI)
        sns.barplot(x='perm_importance', y='feature', data=fi_df.head(10), edgecolor='k')
        plt.title("Top permutation importances (stacking)")
        plt.tight_layout()
        plt.savefig("permutation_importance.png")
        plt.show()
    except Exception as e:
        print("Permutation importance failed:", e)

    # R2 barplot comparison
    try:
        plt.figure(figsize=(10, 5), dpi=DPI)
        plot_df = results_df.sort_values('R2', ascending=False).reset_index()
        sns.barplot(y='index', x='R2', data=plot_df, edgecolor='k')
        plt.title("Model R2 comparison (higher is better)")
        plt.tight_layout()
        plt.savefig("r2_comparison.png")
        plt.show()
    except Exception:
        pass

    print("\nPipeline finished. Inspect CSVs, saved models and PNGs for diagnostics.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    DEFAULT_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "WHR25_Data_Figure_2.1.xlsx")
    parser.add_argument('--data', type=str, default=DEFAULT_DATA_PATH, help="Path to WHR Excel file")
    args = parser.parse_args()
    run_standard_pipeline(args.data)