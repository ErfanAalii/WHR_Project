# WHR Champion Plus - Phase 2: Advanced Analysis

This document describes the second phase of the WHR project, which focuses on advanced model evaluation and deep-dive analysis. This phase should be run *after* the standard pipeline from `WHR_champion_plus.py` has been executed at least once, as it relies on the saved model artifacts.

## 🔬 Features of this Phase

1.  **Time Series Cross-Validation:** Instead of standard K-Fold, this phase uses `TimeSeriesSplit` for cross-validation, which is more appropriate for time-dependent data. It respects the temporal order of the data during validation.
2.  **Alternative Stacking Model:** We experiment with a new `StackingRegressor` that uses a `LightGBM` model as its final meta-learner, potentially capturing more complex relationships between the base models' predictions.
3.  **In-Depth Error Analysis:** This is the core of Phase 2. The script loads the best model from Phase 1 (`stacking_pipeline.joblib`) and performs a detailed analysis of its mistakes:
    - Identifies and lists the top 10 countries with the largest prediction errors.
    - Generates a plot of the error distribution to check for bias.
    - Creates a scatter plot of predicted vs. actual values to visualize performance.
    - Saves all error metrics to a `error_analysis_results.csv` file for further inspection.

## 🚀 How to Run

1.  **Ensure Phase 1 is complete:** Make sure you have already run the main script and that the model files (`best_rf_pipeline.joblib`, `stacking_pipeline.joblib`, etc.) exist in your directory.

2.  **Run the advanced analysis script:**
    ```bash
    python src/WHR_advanced_analysis.py
    ```

## 📦 New Outputs

Running this script will generate the following new files:
- `stacking_lgbm_meta_pipeline.joblib`: The new experimental stacking model with an LGBM meta-learner.
- `error_analysis_results.csv`: A detailed CSV file containing each prediction for the test set, the true value, and the calculated error.
- `error_distribution.png`: A histogram showing the distribution of the model's prediction errors.
- `predictions_vs_actual.png`: A scatter plot comparing the model's predictions to the true `Ladder_score`.

These artifacts provide a much deeper understanding of the model's performance beyond a single R² score.