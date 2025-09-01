# WHR Champion Plus: A Deep Dive into Predicting World Happiness

This repository contains a comprehensive machine learning project for predicting the **Ladder Score** (a metric for national happiness) from the **World Happiness Report (WHR)** data. The project evolves from a standard modeling pipeline to an advanced analysis, demonstrating a full cycle of a data science project.

The project is structured in two main phases:
1.  **Phase 1 (`WHR_champion_plus.py`):** An end-to-end pipeline for data preparation, model training, hyperparameter tuning, and building a `StackingRegressor`.
2.  **Phase 2 (`WHR_advanced_analysis.py`):** An advanced analysis module for robust time-series validation and deep error analysis to understand model limitations.

---

## 📁 Repository Structure
```
.
├─ src/
│   ├─ __init__.py               # Makes 'src' a Python package
│   ├─ WHR_champion_plus.py      # Phase 1: Main training & evaluation pipeline
│   └─ WHR_advanced_analysis.py  # Phase 2: Advanced analysis & evaluation
├─ tests/
│   ├─ __init__.py               # Makes 'tests' a Python package
│   └─ test_whr_champion_plus.py # Unit tests for the main pipeline
├─ data/
│   └─ WHR25_Data_Figure_2.1.xlsx (gitignored)
├─ requirements.txt              # Project dependencies
├─ README.md                     # This main README file
└─ README_Phase_2.md             # Documentation for the advanced analysis phase
```

---

## ✨ Key Features
- **Automated Feature Engineering:** Detects and renames `Explained by:` columns automatically.
- **Robust Preprocessing:** A `scikit-learn` pipeline for imputation (`median`), optional `PolynomialFeatures`, and `StandardScaler`.
- **Systematic Modeling:**
  - Benchmarks baseline models (`LinearRegression`, `Ridge`, `RandomForest`, `XGBoost`, `LightGBM`).
  - Performs `RandomizedSearchCV` for hyperparameter tuning.
  - Builds a `StackingRegressor` with a `Ridge` meta-model for optimal performance.
- **Advanced Analysis (Phase 2):**
  - Implements `TimeSeriesSplit` for realistic, time-aware cross-validation.
  - Conducts in-depth **error analysis** to identify where and why the model fails.
- **Reproducibility:** Saves all artifacts, including trained models (`.joblib`), performance summaries (`.csv`), and analysis plots (`.png`).

---

## 💡 Project Evolution & Key Findings

This project tells a story of iterative improvement driven by data analysis:

1.  **Initial Problem:** Our first models showed poor cross-validation scores (`CV R² ≈ 0.26`) but surprisingly good performance on the test set. This inconsistency pointed to a problem in the training data.
2.  **Data Detective Work:** Analysis revealed that WHR data before **2019** was largely incomplete for the key explanatory variables. Our initial models were being trained on noisy, imputed data, which severely hampered their ability to learn effectively.
3.  **The "Quality over Quantity" Solution:** We revised our strategy to train the models **only on high-quality data from 2019 onwards**.
4.  **The Breakthrough:** Despite reducing the training set size by over 50%, the results were dramatic:
    - **Cross-validation scores skyrocketed** from `0.26` to **`0.78`**, indicating a much healthier and more reliable training process.
    - The final `StackingRegressor` achieved a strong performance with an **`R² of 0.74`** on the 2024 test data.
5.  **Advanced Insights (Phase 2):** Error analysis revealed the model's primary weakness: it systematically overestimates the happiness of countries experiencing **sudden, severe crises** (e.g., war, economic collapse). This is because our features (`GDP`, `Social Support`, etc.) do not capture such abrupt negative shocks.

---

## 🚀 Quickstart

### Requirements
- Python 3.11
- Dependencies listed in `requirements.txt`

### Setup and Execution

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Provide the dataset:**
    Download the dataset (`Data for Figure 2.1`) from the [World Happiness Report website](https://worldhappiness.report/ed/2024/). Rename the file to `WHR25_Data_Figure_2.1.xlsx` and place it inside the `data/` directory.

### Phase 1: Run the Main Pipeline
This step trains all models and saves the necessary artifacts.
```bash
python src/WHR_champion_plus.py
```
This will generate model files (`.joblib`), a performance summary CSV, and plots in the root directory.

### Phase 2: Run the Advanced Analysis
This step uses the models saved in Phase 1 to perform a deeper analysis.
```bash
python src/WHR_advanced_analysis.py
```
For more details, see `README_Phase_2.md`.

---

## 🧾 Data & Train/Test Split

The model is trained using a "sliding window" approach on the WHR dataset:

- **Training Set:** High-quality data from a defined start year up to a cutoff year.
  - Default: **2019 to 2023** (`YEAR_TRAIN_START` to `YEAR_TRAIN_CUTOFF - 1`).
- **Test Set:** Data from the cutoff year onwards.
  - Default: **2024** (`YEAR_TRAIN_CUTOFF`).

These parameters are configurable as constants in `src/WHR_champion_plus.py`.

---

## 🧩 Using the Saved Model
Here is how to load the best-performing model (`stacking_pipeline.joblib`) and make predictions on new data.

```python
import joblib
import pandas as pd

# Load the trained stacking model from the root directory
model = joblib.load("stacking_pipeline.joblib")

# Prepare new data for prediction (column names must match)
new_data = pd.DataFrame({
    'Log_GDP': [10.5, 8.5],
    'Social_support': [0.95, 0.75],
    'Life_expectancy': [70.0, 55.0],
    'Freedom': [0.9, 0.6],
    'Generosity': [0.2, 0.1],
    'Perceptions_of_corruption': [0.2, 0.8]
})

# Get predictions
predictions = model.predict(new_data)
print(f"Predicted Ladder Scores: {predictions}")
```

---

## 🛠️ Further Improvements & Future Work

Based on our findings, the next logical steps to improve the model are:

1.  **Feature Engineering for Volatility:** Introduce new features that capture national instability, such as **Political Stability Index**, **high inflation rates**, or **conflict data**. This would directly address the main weakness identified in our error analysis.
2.  **Explore Robust Models:** Experiment with regressors that are less sensitive to outliers (e.g., `HuberRegressor`), as countries in crisis can be considered outliers.
3.  **Deeper Time-Series Modeling:** For a more sophisticated approach, explore models designed specifically for panel data, such as `LSTMs` or fixed/random effects models.

---

## ✅ Running Tests
To ensure the integrity of the main pipeline, run the unit tests from the **root directory** of the project:
```bash
pytest -q
```

---

## 📜 License
This project is licensed under the MIT License.