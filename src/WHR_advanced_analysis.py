# WHR_advanced_analysis.py
"""
Phase 2: Advanced Analysis for the WHR Champion Plus Project.

This module builds upon the models and data from the standard pipeline
and performs deeper analysis, including:
1.  Time Series Cross-Validation: A more robust validation strategy for time-dependent data.
2.  Alternative Stacking Model: Experimenting with a different meta-model (LightGBM).
3.  Error Analysis: A deep dive into the model's mistakes to understand its weaknesses.
"""

import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import StackingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
import lightgbm as lgb
import warnings

# Import components from our Phase 1 pipeline
from src import WHR_champion_plus as whr_pipeline

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")


def evaluate_with_timeseries_cv(pipeline: whr_pipeline.Pipeline, X_train: pd.DataFrame, y_train: pd.Series):
    """
    Evaluates a given pipeline using Time Series Cross-Validation.

    Args:
        pipeline: The scikit-learn pipeline to evaluate.
        X_train: Training features.
        y_train: Training target.
    """
    print("\n" + "=" * 30 + " Advanced CV: TimeSeriesSplit " + "=" * 30)
    tscv = TimeSeriesSplit(n_splits=4)  # Use 4 splits for time series data
    scores = cross_val_score(pipeline, X_train, y_train, cv=tscv, scoring='r2', n_jobs=whr_pipeline.N_JOBS)

    print(f"\nEvaluating pipeline using TimeSeriesSplit...")
    print(f"  CV R2 Scores per split: {[f'{s:.4f}' for s in scores]}")
    print(f"  CV R2 mean: {scores.mean():.4f} | std: {scores.std():.4f}")
    print("-" * 40)


def build_and_evaluate_lgbm_stack(X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Builds and evaluates a Stacking Regressor using LightGBM as the meta-model.
    """
    print("\n" + "=" * 30 + " Experiment: Stacking with LightGBM Meta-Model " + "=" * 30)

    # Load the best tuned models from Phase 1 to use as base estimators
    try:
        rf_pipe = joblib.load("best_rf_pipeline.joblib")
        xgb_pipe = joblib.load("best_xgb_pipeline.joblib")
        lgb_pipe = joblib.load("best_lgb_pipeline.joblib")
    except FileNotFoundError:
        print("Error: Tuned models from Phase 1 not found. Please run the standard pipeline first.")
        return

    estimators = [
        ('RandomForest', rf_pipe),
        ('XGBoost', xgb_pipe),
        ('LightGBM', lgb_pipe)
    ]

    # Define the new Stacking Regressor with LGBM as the final estimator
    lgbm_meta_model = lgb.LGBMRegressor(random_state=whr_pipeline.RANDOM_STATE, verbose=-1)
    stacking_lgbm = StackingRegressor(
        estimators=estimators,
        final_estimator=lgbm_meta_model,
        n_jobs=whr_pipeline.N_JOBS,
        cv='prefit'  # Use pre-fitted models as base estimators
    )

    print("\nFitting Stacking Regressor with LGBM meta-model...")
    # We must refit the stacker, which in turn uses the pre-fitted base models
    stacking_lgbm.fit(X_train, y_train)

    # Save the new advanced model
    joblib.dump(stacking_lgbm, "stacking_lgbm_meta_pipeline.joblib")
    print("Saved new model to stacking_lgbm_meta_pipeline.joblib")

    # Evaluate on the test set
    preds_stack = stacking_lgbm.predict(X_test)
    whr_pipeline.print_eval("Stacking (LGBM Meta)", y_test, preds_stack)


def perform_error_analysis(model_path: str, test_df: pd.DataFrame, features: list):
    """
    Performs a detailed error analysis on a trained model's predictions.

    Args:
        model_path: Path to the saved .joblib model file.
        test_df: The test dataframe containing true values and other info.
        features: List of feature names used for prediction.
    """
    print("\n" + "=" * 30 + " Deep Dive: Error Analysis " + "=" * 30)

    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}. Cannot perform error analysis.")
        return

    X_test = test_df[features]
    y_test = test_df['Ladder_score']

    predictions = model.predict(X_test)

    # Create a new DataFrame for analysis
    analysis_df = test_df.copy()
    analysis_df['prediction'] = predictions
    analysis_df['error'] = y_test - predictions
    analysis_df['abs_error'] = abs(analysis_df['error'])

    # Save the analysis results to CSV
    analysis_df.to_csv("error_analysis_results.csv", index=False)
    print("Saved detailed error analysis to error_analysis_results.csv")

    # Display the worst predictions
    print("\n--- Top 10 Worst Predictions (Highest Absolute Error) ---")
    print(analysis_df.sort_values('abs_error', ascending=False).head(10)[
              ['Country', 'Year', 'Ladder_score', 'prediction', 'error']])

    # --- Visualizations ---
    # 1. Error Distribution Plot
    plt.figure(figsize=(10, 6))
    sns.histplot(analysis_df['error'], kde=True, bins=20)
    plt.title("Distribution of Prediction Errors")
    plt.xlabel("Error (True - Predicted)")
    plt.axvline(analysis_df['error'].mean(), color='red', linestyle='--',
                label=f"Mean Error: {analysis_df['error'].mean():.2f}")
    plt.legend()
    plt.tight_layout()
    plt.savefig("error_distribution.png", dpi=whr_pipeline.DPI)
    plt.show()

    # 2. Predictions vs. Actual Values Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=y_test, y=predictions)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
    plt.title("Predictions vs. Actual Values")
    plt.xlabel("Actual Ladder Score")
    plt.ylabel("Predicted Ladder Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("predictions_vs_actual.png", dpi=whr_pipeline.DPI)
    plt.show()


def main():
    """Main function to run the advanced analysis pipeline."""
    print("\n" + "*" * 20 + " RUNNING PHASE 2: ADVANCED ANALYSIS " + "*" * 20)

    # --- 1. Load and Prepare Data (reusing Phase 1 logic) ---
    DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "WHR25_Data_Figure_2.1.xlsx")
    df = whr_pipeline.load_data(DATA_PATH)
    train_df, test_df, features = whr_pipeline.prepare_df(
        df,
        year_train_start=whr_pipeline.YEAR_TRAIN_START,
        year_train_cutoff=whr_pipeline.YEAR_TRAIN_CUTOFF
    )
    X_train = train_df[features]
    y_train = train_df['Ladder_score']
    X_test = test_df[features]
    y_test = test_df['Ladder_score']

    # --- 2. Evaluate with TimeSeriesSplit ---
    # We'll use the baseline RandomForest pipeline for this demonstration
    preproc, selector = whr_pipeline.build_preprocessor(features, poly_degree=1, select_k=6)
    rf_baseline_pipe = whr_pipeline.Pipeline([
        ('preproc', preproc),
        ('select', selector),
        (
        'model', whr_pipeline.RandomForestRegressor(random_state=whr_pipeline.RANDOM_STATE, n_jobs=whr_pipeline.N_JOBS))
    ])
    evaluate_with_timeseries_cv(rf_baseline_pipe, X_train, y_train)

    # --- 3. Experiment with a new Stacking Model ---
    # Note: This requires the tuned models from Phase 1 to be present
    build_and_evaluate_lgbm_stack(X_train, y_train, X_test, y_test)

    # --- 4. Perform Deep Error Analysis ---
    # We'll analyze the standard stacking model from Phase 1
    perform_error_analysis("stacking_pipeline.joblib", test_df, features)

    print("\n" + "*" * 20 + " ADVANCED ANALYSIS FINISHED " + "*" * 20)


if __name__ == "__main__":
    main()
