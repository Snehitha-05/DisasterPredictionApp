# AI Disaster Prediction System (Beginner Guide)

This project predicts **disaster type** from historical disaster event details.

The model predicts one of these 3 classes:
- `Wildfire`
- `Flood`
- `Earthquake`

This README is written for users who are new to:
- machine learning
- data preprocessing
- feature engineering
- model training
- Streamlit UI

---

## 1. What This Project Does

You give simple disaster event inputs (year, deaths, affected people, damage, etc.).

The app:
1. Creates extra features from your inputs.
2. Scales features the same way as training.
3. Uses a trained ensemble model.
4. Returns predicted disaster type + probabilities.

Main app file: `main.py`

---

## 2. Complete Project Structure (All Files)

```text
.
├── README.md
├── main.py
├── setup.py
├── data/
│   └── raw/
│       └── emdat_disasters.csv
├── notebooks/
│   ├── data_exploration.ipynb
│   ├── disaster_prediction_model.pkl
│   ├── ensemble_model_only.pkl
│   ├── feature_scaler.pkl
│   └── best_model.h5
├── streamlit_templates/
│   └── uber_pickups.py
└── gradio_templates/
    ├── chatbot/
    │   └── chatbot.py
    └── classify_animals/
        ├── classify_animals.py
        ├── labels.txt
        └── cheetah.jpg
```

---

## 3. Which Files Are Core vs Template

Core project files:
- `main.py`: production Streamlit UI and prediction logic.
- `setup.py`: creates folders, checks dependencies, downloads dataset from Kaggle.
- `data/raw/emdat_disasters.csv`: source dataset used for analysis/training.
- `notebooks/data_exploration.ipynb`: full exploration + preprocessing + training workflow.
- `notebooks/disaster_prediction_model.pkl`: final model package loaded by app.
- `notebooks/ensemble_model_only.pkl`: backup saved ensemble model.
- `notebooks/feature_scaler.pkl`: backup scaler.
- `notebooks/best_model.h5`: neural network model artifact.

Template/demo files (not required for disaster prediction flow):
- `streamlit_templates/uber_pickups.py`
- `gradio_templates/chatbot/chatbot.py`
- `gradio_templates/classify_animals/classify_animals.py`
- `gradio_templates/classify_animals/labels.txt`
- `gradio_templates/classify_animals/cheetah.jpg`

---

## 4. Dataset Details

File: `data/raw/emdat_disasters.csv`

Current shape:
- Rows: `10,431`
- Columns: `13`

Columns:
- `Year`
- `Country`
- `ISO`
- `Disaster Group`
- `Disaster Subroup`
- `Disaster Type`
- `Disaster Subtype`
- `Total Events`
- `Total Affected`
- `Total Deaths`
- `Total Damage (USD, original)`
- `Total Damage (USD, adjusted)`
- `CPI`

Main target distribution (top classes):
- Flood: `3,837`
- Storm: `2,761`
- Earthquake: `1,087`
- Wildfire: `374`

---

## 5. End-to-End Pipeline (Simple)

### Step A: Setup and data download
Run:
```bash
python setup.py
```

`setup.py` does:
1. Creates directories (`data/raw`, `data/processed`, `notebooks`, `src`, `models`).
2. Checks Kaggle API key at `.kaggle/kaggle.json`.
3. Checks required packages.
4. Downloads Kaggle dataset `mexwell/natural-disasters-emergency-events-database`.
5. Renames CSV to `data/raw/emdat_disasters.csv`.
6. Validates dataset shape/columns.

If Kaggle auto-download fails, use manual download into `data/raw/` and name it `emdat_disasters.csv`.

### Step B: Notebook exploration + preprocessing + training
Notebook:
- `notebooks/data_exploration.ipynb`

High-level phases inside notebook:
1. Load data robustly (handles CSV parsing issues).
2. Explore disaster class distribution.
3. Analyze missing values.
4. Preprocess data:
   - numerical imputation
   - categorical imputation
   - encoding
5. Handle class imbalance (oversampling strategy).
6. Train models (NN / XGBoost / ensemble experiments).
7. Run leak-detection diagnostics.
8. Build final leak-free 3-class model.
9. Save model artifacts for Streamlit.

### Step C: Run UI app
Run:
```bash
streamlit run main.py
```

Open local Streamlit URL shown in terminal.

---

## 6. Preprocessing and Feature Engineering (Beginner View)

Base input features used in the final app pipeline:
- `Year`
- `Total Events`
- `Total Affected`
- `Total Deaths`
- `Total Damage (USD, original)`
- `Total Damage (USD, adjusted)`
- `Total Damage (USD, original)_missing_flag`
- `Total Damage (USD, adjusted)_missing_flag`

Engineered features added before prediction (in `main.py`):
- `mortality_rate = deaths / (affected + 1)`
- `damage_per_death = adjusted_damage / (deaths + 1)`
- `log_deaths = log1p(deaths)`
- `log_affected = log1p(affected)`
- `log_damage = log1p(adjusted_damage)`
- `is_modern = 1 if year >= 1990 else 0`
- `disaster_era` (year bucket: historical/mid/modern)
- `year_damage_norm` (year and damage interaction)
- `impact_score = log1p(deaths * affected)`
- `high_casualty` flag
- `high_economic` flag

Total model input features after engineering:
- `19` features

---

## 7. Algorithms Used (Very Simple Explanation)

### In experimentation notebook
- Neural Network: learns non-linear patterns.
- XGBoost: strong boosted tree classifier.
- Random Forest / Extra Trees / Gradient Boosting: tree ensembles.
- Voting Ensemble: combines model probabilities.

### In deployed app model
The loaded model is a **soft voting ensemble** of:
- XGBoost
- Random Forest
- Extra Trees
- Gradient Boosting

The model package stored in `notebooks/disaster_prediction_model.pkl` contains:
- trained ensemble model
- fitted scaler
- feature names/order
- class names
- metadata for reproducibility

Verified metadata from current saved artifact:
- `target_names`: `['Wildfire', 'Flood', 'Earthquake']`
- `feature_names`: `19` engineered features
- `test_accuracy`: `0.7823899371069183` (~78.24%)

---

## 8. Input Requirements in UI (Exact)

In `main.py`, user must provide:
1. `Year of Disaster` (slider): **1950 to 2025**
2. `Number of Events`: **1 to 50**
3. `Total Affected People`: **0 to 5,000,000**
4. `Total Deaths`: **0 to 50,000**
5. `Economic Damage (Original USD)`: **0 to 100,000,000,000**
6. `Economic Damage (Adjusted USD)`: **0 to 100,000,000,000**

Then click:
- `Predict Disaster Type`

Output shown:
- predicted class
- confidence/probability bars for all classes
- radar chart of input profile
- explanation cards and key metrics

---

## 9. Project Flowchart

```mermaid
flowchart TD
    A[Start] --> B[Run setup.py]
    B --> C[Download/Validate EM-DAT CSV]
    C --> D[Open data_exploration.ipynb]
    D --> E[Explore + Clean + Encode]
    E --> F[Feature Engineering + Balancing]
    F --> G[Train Models + Evaluate]
    G --> H[Leak Check + Final 3-Class Model]
    H --> I[Save pkl artifacts]
    I --> J[Run streamlit run main.py]
    J --> K[User enters disaster details]
    K --> L[App creates engineered features]
    L --> M[Scale + Predict with ensemble]
    M --> N[Show class + probabilities + explanation]
```

---

## 10. User Flow (Beginner)

```mermaid
flowchart LR
    U[User opens Streamlit app] --> I[Fill 6 input fields]
    I --> P[Click Predict]
    P --> R[See predicted class]
    R --> S[See confidence and probability chart]
    S --> T[Review detailed explanation and metrics]
```

---

## 11. How to Run From Scratch (Beginner Commands)

### 1) Install dependencies
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost imbalanced-learn tensorflow streamlit plotly kaggle
```

### 2) Setup + dataset download
```bash
python setup.py
```

### 3) (Optional) Re-run notebook training
```bash
jupyter notebook notebooks/data_exploration.ipynb
```

### 4) Launch prediction UI
```bash
streamlit run main.py
```

---

## 12. Important Notes for Beginners

- This is an educational ML project.
- Predictions are based on historical patterns, not real-time sensors.
- Use official disaster agencies for real emergency decisions.
- Notebook contains many experiments; final deployed app reads `notebooks/disaster_prediction_model.pkl`.

---

## 13. Quick File-by-File Reference

- `main.py`: Streamlit interface + prediction pipeline.
- `setup.py`: setup and Kaggle download utility.
- `notebooks/data_exploration.ipynb`: full experimentation journey.
- `notebooks/disaster_prediction_model.pkl`: main model package used by app.
- `notebooks/ensemble_model_only.pkl`: saved ensemble backup.
- `notebooks/feature_scaler.pkl`: saved scaler backup.
- `notebooks/best_model.h5`: neural network checkpoint artifact.
- `data/raw/emdat_disasters.csv`: dataset source file.
- `streamlit_templates/uber_pickups.py`: unrelated Streamlit sample.
- `gradio_templates/chatbot/chatbot.py`: unrelated Gradio sample.
- `gradio_templates/classify_animals/classify_animals.py`: unrelated Gradio image-classification sample.
- `gradio_templates/classify_animals/labels.txt`: ImageNet labels for Gradio sample.
- `gradio_templates/classify_animals/cheetah.jpg`: sample image for Gradio sample.
