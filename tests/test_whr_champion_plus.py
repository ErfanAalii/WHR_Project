# test_whr_champion_plus.py
"""
Unit tests for WHR_champion_plus.py

These tests validate:
- Data loading & feature detection
- Preprocessing & feature selection
- Model training (baselines and tuned)
- Stacking and artifact export
- A minimal prediction sanity check

The end-to-end test is optimized for speed and determinism (CI/CD friendly).
"""

import os
import pandas as pd
import pytest
import joblib

# Import the target module
from src import WHR_champion_plus as whr

# eval_metrics is now defined in the main module, so we don't need to redefine it here.

# ---------- Fixtures ----------
@pytest.fixture
def dummy_data(tmp_path):
    """
    Create a synthetic dataset with the minimal required columns.
    Includes years 2019-2024 to test the new training window logic.
    """
    df = pd.DataFrame({
        "Country name": [f"C{i}" for i in range(10)],
        "Year": [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024],
        "Ladder score": [5.1, 5.3, 5.6, 5.9, 6.0, 6.2, 6.4, 6.7, 6.9, 7.0],
        "Explained by: Log GDP per capita": [9.0, 9.1, 9.2, 9.3, 9.4, 9.5, 9.6, 9.7, 9.8, 9.9],
        "Explained by: Social support": [0.7, 0.72, 0.74, 0.75, 0.77, 0.78, 0.8, 0.82, 0.84, 0.85],
        "Explained by: Healthy life expectancy": [58, 59, 60, 61, 62, 63, 64, 65, 66, 67],
        "Explained by: Freedom to make life choices": [0.45, 0.46, 0.47, 0.48, 0.49, 0.5, 0.52, 0.53, 0.55, 0.56],
        "Explained by: Generosity": [0.1, 0.11, 0.1, 0.12, 0.11, 0.1, 0.09, 0.08, 0.09, 0.1],
        "Explained by: Perceptions of corruption": [0.2, 0.22, 0.21, 0.23, 0.22, 0.24, 0.25, 0.26, 0.27, 0.28],
    })
    file_path = tmp_path / "dummy.xlsx"
    df.to_excel(file_path, index=False)
    return str(file_path)


@pytest.fixture
def speedup_config():
    """
    Reduce iterations and CV folds to speed up tests.
    Makes pipeline deterministic & CI-friendly.
    """
    whr.N_ITER_SEARCH = 4
    whr.CV_FOLDS = 3
    whr.N_JOBS = 2


# ---------- Tests ----------
def test_load_data(dummy_data):
    df = whr.load_data(dummy_data)
    assert not df.empty
    assert "Ladder score" in df.columns


def test_detect_features(dummy_data):
    df = pd.read_excel(dummy_data)
    feats = whr.detect_features(df)
    assert len(feats) >= 3


# --- UPDATED TEST ---
def test_prepare_df(dummy_data):
    """Test the data preparation with the new start and cutoff year logic."""
    df = pd.read_excel(dummy_data)
    # Use the new function signature with both start and cutoff years
    train_df, test_df, features = whr.prepare_df(df, year_train_start=2020, year_train_cutoff=2023)

    assert not train_df.empty
    assert not test_df.empty
    assert "Ladder_score" in train_df.columns
    assert isinstance(features, list) and len(features) > 0

    # Add more specific checks for the new logic
    assert all(train_df['Year'].isin([2020, 2021, 2022]))
    assert all(test_df['Year'].isin([2023, 2024]))


# --- UPDATED TEST ---
def test_build_preprocessor(dummy_data):
    df = pd.read_excel(dummy_data)
    # Update the call to prepare_df to match the new signature
    _, _, features = whr.prepare_df(df, year_train_start=whr.YEAR_TRAIN_START, year_train_cutoff=whr.YEAR_TRAIN_CUTOFF)
    preproc, selector = whr.build_preprocessor(features, poly_degree=1, select_k=3)
    assert preproc is not None
    assert selector is not None


def test_eval_and_print_metrics():
    y_true = [3, 4, 5]
    y_pred = [2.9, 4.1, 5.2]
    metrics = whr.eval_metrics(y_true, y_pred)
    assert {"R2", "MAE", "MSE"}.issubset(metrics.keys())
    res = whr.print_eval("DummyModel", y_true, y_pred)
    assert isinstance(res, dict)


# --- UPDATED TEST ---
def test_end_to_end(dummy_data, speedup_config, tmp_path):
    """
    Full pipeline test on synthetic data.
    Runs training, tuning, stacking, and artifact export.
    """
    # Changed whr.main to the new function name whr.run_standard_pipeline
    whr.run_standard_pipeline(dummy_data)

    # Check that expected artifacts exist
    assert os.path.exists("model_performance_tuned_summary.csv")
    assert os.path.exists("best_rf_pipeline.joblib")
    assert os.path.exists("best_xgb_pipeline.joblib")
    assert os.path.exists("best_lgb_pipeline.joblib")
    assert os.path.exists("stacking_pipeline.joblib")

    # Load one model and run a quick prediction
    model = joblib.load("best_rf_pipeline.joblib")
    df = pd.read_excel(dummy_data)

    # Update the call to prepare_df to use the same constants as the pipeline
    # This ensures the test set for this check is identical to the one used in the run
    _, test_df, features = whr.prepare_df(
        df,
        year_train_start=whr.YEAR_TRAIN_START,
        year_train_cutoff=whr.YEAR_TRAIN_CUTOFF
    )

    preds = model.predict(test_df[features])
    assert len(preds) == len(test_df)