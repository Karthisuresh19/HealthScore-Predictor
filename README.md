# HealthScore-Predictor

Predicting the outcome of San Francisco restaurant health inspections (**Pass**, **Conditional Pass** or **Closure**) from each restaurant's inspection history, with a web dashboard for inspectors and customers.

The full write-up is in [`notebooks/Process_Notebook.ipynb`](notebooks/Process_Notebook.ipynb). The slides and report are `Team06_DSWP.pptx` and `Team06_DSWP.pdf`.


## Update (December 2026)

The first scores in this project were too good. The city's 2020 to 2023 file has one row per violation, and we treated each row as one inspection. So "the last 3 inspections" often looked at rows of the same visit and saw its result.

`notebooks/Model/closure_risk_fixed.ipynb` groups the 65,504 rows into 31,728 visits, rebuilds the history features and chooses the model on training data only. It was tested on 9,519 later visits with 254 closures, using only what is known before a visit:

| | Closures found in the riskiest 20% | ROC-AUC |
|---|---|---|
| Random order | 20% | 0.50 |
| **Fixed model, all visits** | **56%** (95% interval 50% to 62%) | **0.74** |
| Fixed model, routine visits only | 50% (43% to 59%) | 0.71 |

The model is for deciding which restaurants to check first. It can't reliably say yes or no for a single restaurant, because fewer than 3% of visits end in a closure.

The results further down come from the first version.

## My contribution

This is a team project of 3 members. I was responsible for data cleaning, final modelling and the project write-up. The backend and dashboard were built by teammates.

### Data cleaning and merging (`notebooks/Data_cleaning_final.ipynb`)
- Cleaned the 2020–2023 and 2024–present DataSF inspection datasets, which have different column schemas, and merged them into one dataset. Including the older years increased the number of rare-class examples.
- Imputed missing values, removed duplicates and redundant geographic columns, and mapped inspections to San Francisco neighbourhoods using the DataSF ZIP-code crosswalk.
- Ran the exploratory analysis. It showed that static attributes such as violation count and violation code were weak predictors, while past outcomes carried most of the signal.

### Feature engineering and final modelling (`notebooks/Model/XGBoost_RF_training_final.ipynb`)
- Built history features from each restaurant's earlier inspections: the majority outcome of the last 3 inspections, the average violation count over the last 3, days since the last inspection, and a first-inspection flag.
- Used a **time-based 70/30 split** (train on earlier inspections, test on later ones) to avoid the leakage that inflated scores under a random split.
- Compared Random Forest, XGBoost and KNN, with class weights, undersampling, SMOTE and randomized search scored on F1 for Closure, the rarest class.
- Selected a **Random Forest** with tuned class weights. On 19,652 test inspections it reached:
  - **0.96 precision / 0.51 F1** on Conditional Pass
  - **0.83 precision / 0.38 F1** on Closure
  - **0.62 macro F1** and 0.94 accuracy

  This beat the best XGBoost, which reached 0.47 precision and 0.33 F1 on Closure.
- Analysed decision thresholds for the precision/recall trade-off on Closure, and feature importance.
- Saved the final model and metrics, which the backend uses.

### Earlier experiments
- `notebooks/DataCleaning/imputeNullValuev1.1.ipynb`: the first null-imputation work, with quick baseline models.
- `notebooks/Model/RandomForest_KNN_Train.ipynb`: Random Forest and KNN for the earlier pass/fail formulation, trained on the original, SMOTE and GAN-augmented training sets.

### Write-up and documentation
- Wrote the project's process notebook (`notebooks/Process_Notebook.ipynb`), covering motivation, related work, EDA findings, modelling choices, evaluation strategy, results and limitations.
- Cleaned up the repository: removed duplicate notebooks and data, and fixed broken file paths and requirements. I also wrote the project README and the notebooks guide.


## START HERE

Health inspections are usually reactive: they happen on a schedule or after a complaint. This project asks whether a model can flag restaurants likely to receive a bad outcome at their next inspection, as a second opinion for inspectors.

The target is the categorical inspection outcome rather than a numerical score, because that matches the decision inspectors actually make. The main difficulties are:

- **Imbalanced classes.** About 85% of inspections in the modelling data are Pass. Conditional Pass and Closure are rare.
- **Temporal structure.** A restaurant's past inspections strongly influence its next one.
- **Weak static features.** Attributes such as violation count, violation code or inspection type alone did not explain the outcomes.

## Data

| Source | Used for |
|---|---|
| [DataSF](https://datasf.org/) Health Inspection Scores, 2020–2023 and 2024–present | Model training: the core dataset |
| DataSF Analysis Neighborhoods ↔ ZIP code crosswalk | Mapping inspections to neighbourhoods |
| Google Places API: ratings, review counts, reviews | **Dashboard only.** Shown next to inspection results in the customer view. Not used by the model. |

Each row of the modelling dataset is **one inspection**. The 2020–2023 and 2024–present datasets have different column schemas, so they were cleaned separately and then merged. Including the older years increases the number of rare-class examples.

> **About Google Places:** The original plan was to combine Google review data with inspection data and test whether lower ratings predict worse inspections. In the end, the final model uses inspection-history features only. The Google data is matched to restaurants by fuzzy name matching, geographic distance and address normalisation, and is used only for display in the dashboard.

## Method

### 1. Cleaning and merging
The team imputed missing values, removed duplicates and redundant geographic columns, aligned the schemas of the two time periods and merged them. See `notebooks/Data_cleaning_final.ipynb`.

### 2. Exploratory analysis
The initial assumptions, that violation count or specific violation codes predict outcomes, did not hold up. **Past inspection outcomes carried most of the predictive signal**, so feature engineering focused on history.

### 3. Feature engineering
All engineered features use only earlier inspections of the same restaurant:

- `prev_rating_majority_3`: the most common outcome of the last 3 inspections
- `avg_violation_count_last_3`: average violation count over the last 3 inspections
- `days_since_last_inspection`
- `is_first_inspection`

These are combined with one-hot encoded neighbourhood and inspection type. The features are built at the start of `notebooks/Model/XGBoost_RF_training_final.ipynb`, which saves them as `data/clean/model_dataset.csv`.

### 4. Avoiding leakage
The first experiments used a random train/test split. Because history features link inspections of the same restaurant, this leaked future information and inflated the scores. The final evaluation uses a **time-based split**: training on earlier inspections and testing on later ones. Scores dropped as a result, but they now reflect real performance.

### 5. Modelling
All modelling and results are in [`notebooks/Model/XGBoost_RF_training_final.ipynb`](notebooks/Model/XGBoost_RF_training_final.ipynb). The other model notebooks are earlier tests.

- **Split:** the data is sorted by inspection date. The first 70% is used for training (45,852 inspections) and the last 30% for testing (19,652). Every model below is evaluated on this same test set.
- **Models:** XGBoost, Random Forest and KNN.
- **Imbalance strategies:** class weights, random undersampling of Pass and SMOTE oversampling.
- **Tuning:** randomized search, scored on F1 for Closure.
- **Model selection:** based on F1 for Conditional Pass and Closure rather than overall accuracy. A model that always predicts Pass would already score about 92% accuracy on the test set.

## Results

### Final models (time-based test set, 19,652 inspections)

| Model | Conditional Pass<br>precision / recall / F1 | Closure<br>precision / recall / F1 | Macro F1 | Accuracy | Weighted ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest (chosen)** | 0.96 / 0.35 / **0.51** | 0.83 / 0.24 / **0.38** | **0.62** | **0.94** | 0.69 |
| XGBoost (tuned, Pass undersampled) | 0.66 / 0.39 / 0.49 | 0.47 / 0.25 / 0.33 | 0.59 | 0.93 | 0.70 |

- **Random Forest settings:** `n_estimators=200`, `min_samples_leaf=10`, `max_features='sqrt'`, `class_weight={0:1, 1:2, 2:4}`.
- **XGBoost settings:** `max_depth=8`, `learning_rate=0.01`, `n_estimators=200`, `subsample=0.6`, `colsample_bytree=0.6`, trained with Pass undersampled to 10,000 examples.

**Why Random Forest:** both models catch about the same share of risky inspections (similar recall). But Random Forest is far more often right when it raises a flag: Closure precision is 0.83 against 0.47, and Conditional Pass precision is 0.96 against 0.66. That gives it the better F1 on both minority classes.

### What the experiments showed
Closure F1 on the same test set, for each attempt:

| Experiment | Closure F1 | Finding |
|---|---|---|
| XGBoost baseline | 0.21 | |
| XGBoost with balanced class weights | 0.15 | Class weights alone made it worse |
| XGBoost tuned, class weights `{1:3, 2:9}` | 0.21 | Tuning didn't help |
| XGBoost tuned, Pass undersampled | 0.33 | Undersampling was what helped XGBoost |
| Random Forest baseline | 0.23 | |
| Random Forest, `class_weight='balanced'` | 0.18 | Fully balanced weights overcorrected |
| **Random Forest tuned, moderate weights `{1:2, 2:4}`** | **0.38** | Biggest single improvement |
| Random Forest tuned, Pass undersampled | 0.39 | About the same as weights, so not needed |
| SMOTE + Pass undersampling (RF and XGBoost) | 0.18–0.19 | Synthetic samples didn't help |
| KNN on the same SMOTE data | 0.09 | Poor; overall accuracy fell to 0.71 |
| Adding violation codes as features | 0.39 (RF) | No real gain with simple encoding; proper NLP might help |

**Decision threshold:** lowering or raising the probability cutoff for Closure trades precision against recall. For both models, the best Closure F1 is about 0.39, at a threshold of about 0.68. The threshold can be set to suit the use case, for example favouring recall if missing a closure is costly.

### Interpretation
- When the model flags a Conditional Pass or Closure, it is usually right: precision is high.
- It misses most risky inspections, especially closures: recall is low.
- Weighted ROC-AUC is only about 0.69, so ranking restaurants by risk is modest.
- Feature importance is dominated by `prev_rating_majority_3`. The model mainly learns that past outcomes repeat, which is a temporal correlation rather than a causal explanation.

## Limitations and future work
- Closures are still under-detected.
- Performance depends on the dataset being kept up to date with new inspections.
- Merging datasets with inconsistent schemas was error-prone. A single consistent source would help.
- The violation description text was not used. NLP on it could add signal.
- Operational or environmental features could be explored.

## Application

| Part | Stack | Purpose |
|---|---|---|
| `backend/` | FastAPI, scikit-learn, XGBoost | Serves predictions and data to the dashboard |
| `dashboardv1/` | React, Recharts, Leaflet | **Inspector view:** historical data to prioritise high-risk restaurants. **Customer view:** pick a neighbourhood and see recent inspection history alongside Google ratings. |

## Project structure

```
HealthScore-Predictor/
├── data/
│   ├── raw/                 # Original DataSF and Google Places downloads
│   ├── clean/               # Cleaned and merged data; model_dataset.csv is the final modelling set
│   │   ├── encoded/         # Encoded dataset (early pass/fail tests)
│   │   └── train/ val/ test/  # Splits incl. SMOTE and GAN training sets (early pass/fail tests)
│   └── processed/
├── notebooks/               # See notebooks/README.md for what each notebook does
├── backend/                 # FastAPI server and saved models
├── dashboardv1/             # React dashboard
├── requirement.txt          # Python packages for the notebooks
├── Team06_DSWP.pdf / .pptx  # Report and presentation
└── README.md
```

## Setup

### Notebooks
```bash
git clone https://github.com/LkNeha/HealthScore-Predictor.git
cd HealthScore-Predictor
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirement.txt
```

To reproduce the results, run `Data_cleaning_final` → `Model/XGBoost_RF_training_final` → `Process_Notebook`. These use relative paths and work as they are; see `notebooks/README.md` for details. Some of the earlier test notebooks contain absolute paths from team members' machines, and that file lists them.

### Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload     # runs on http://localhost:8000
```

### Dashboard
```bash
cd dashboardv1
npm install
npm start                     # expects the backend at http://localhost:8000
```

The dashboard reads the API address from `REACT_APP_API_BASE_URL` in `dashboardv1/.env` and falls back to `http://localhost:8000`.

## Related work
- Jay Ozer, [*Machine teaching restaurant inspection health scores*](https://medium.com/analytics-vidhya/machine-teaching-restaurant-inspection-health-scores-eb7f2201a964). Uses the same San Francisco data (2016–2019) and runs into similar data-quality issues.
- Work on risk-based inspection prioritisation, which uses historical inspection data for prediction.

## Authors
Team 06. See the [contributors](https://github.com/LkNeha/HealthScore-Predictor/graphs/contributors) list.

## Acknowledgments
- San Francisco Department of Public Health and DataSF for the inspection data
- Google Places API for restaurant information used in the dashboard

---
Developed for educational purposes as part of a university course project.
