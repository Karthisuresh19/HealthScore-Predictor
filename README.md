# HealthScore-Predictor

This project ranks San Francisco restaurants by their risk of being closed at a health inspection, so inspectors know where to go first. It comes with a web dashboard for inspectors and customers.

**Main result:** if inspectors visit the 20% of restaurants the model ranks as riskiest, they find **56% of all closures**. Visiting 20% at random would find about 20%. This was tested on 9,519 later visits, using only what is known before each visit.

The final model is in [`notebooks/Model/closure_risk_fixed.ipynb`](notebooks/Model/closure_risk_fixed.ipynb).

> **Correction, December 2026.** The first version of this project reported 0.83 precision on closures. That number was wrong, because of a mistake in how we read the data. This README shows the corrected results, and [What went wrong in the first version](#what-went-wrong-in-the-first-version) explains the mistake. The process notebook, report and slides were written before the correction and still show the old numbers.

## My contribution

This is a team project of 3 members. I was responsible for data cleaning, final modelling and the project write-up. The backend and dashboard were built by teammates.

- **Cleaning and merging** (`notebooks/Data_cleaning_final.ipynb`): merged the 2020–2023 and 2024–present DataSF inspection files, which have different columns, filled missing values, and removed exact duplicates and redundant columns.
- **Exploratory analysis:** a restaurant's past results said more about its next visit than fixed details such as the violation code.
- **First models** (`notebooks/Model/XGBoost_RF_training_final.ipynb`): compared Random Forest, XGBoost and KNN with class weights, undersampling, SMOTE and randomized search.
- **Correction and final model** (`notebooks/Model/closure_risk_fixed.ipynb`): found that many inspections were counted several times, combined the 65,504 rows into 31,728 visits, rebuilt the history features and retrained. With more of each restaurant's history and a tuned Random Forest, the share of closures found in the top 20% rose from 43% to 56%.
- **Write-up:** the process notebook, this README and the notebooks guide.

## Why this project

Health inspections usually happen on a schedule or after a complaint. An inspector can't be everywhere, so the useful question is which restaurants to visit first.

Three things make it hard:

- **Closures are rare.** Of all visits, 92.8% end in a Pass, 4.5% in a Conditional Pass and 2.7% in a Closure.
- **Many restaurants have little history.** In 56% of the test visits, the restaurant had 2 earlier visits or fewer.
- **Fixed details say little.** Knowing the type of violation or the area wasn't enough to explain the outcomes.

## Data

| Source | Used for |
|---|---|
| [DataSF](https://datasf.org/) Health Inspection Scores, 2020–2023 and 2024–present | Training and testing the model |
| DataSF Analysis Neighborhoods ↔ ZIP code crosswalk | Neighbourhoods in the first version and the dashboard. The final model doesn't use them |
| Google Places API: ratings, review counts, reviews | **Dashboard only.** Shown next to inspection results in the customer view |

The two inspection files are built differently, and this matters. The 2020–2023 file has **one row per violation**, so a visit with 6 violations has 6 rows. The final notebook groups rows with the same name, address and date into one visit: 65,504 rows become **31,728 visits** to 9,617 restaurants, from March 2020 to June 2025.

> **About Google Places:** the original plan was to test whether low ratings go together with bad inspections. In the end the model uses inspection history only. Google data is matched to restaurants by name, distance and address, and is only displayed in the dashboard.

## Method

1. **One row per visit.** Rows are grouped as described above.
2. **History features.** Each one uses only earlier visits of the same restaurant:
   - most common result of the last 3 visits
   - average number of violations in the last 3 visits, and the number at the last visit
   - days since the last visit, and whether this is the first one
   - number of earlier visits, closures and conditional passes

   The type of visit (routine, complaint, reinspection and so on) is added too, because it's known before the visit.
3. **Split by time.** The model trains on the first 70% of visits and is tested on the last 30% (9,519 visits from 19 August 2024). This is how it would be used in real life: learn from the past, predict what comes next.
4. **Choose the model without touching the test data.** Two Random Forests and a logistic regression were compared on the last part of the training data. A Random Forest with `min_samples_leaf=50` came out on top.
5. **Rank.** The model gives each visit a closure risk. Visits are sorted by that risk, and we count how many real closures fall in the top part of the list.

## Results

Tested on 9,519 visits, of which 254 ended in a closure:

| Visit the riskiest... | Closures found by the model | At random |
|---|---|---|
| 5% | 22% | 5% |
| 10% | 37% | 10% |
| **20%** | **56%** | **20%** |
| 30% | 64% | 30% |
| 50% | 84% | 50% |

- **How sure is the 56%?** With 254 closures, the 95% interval is 50% to 62%. Repeating the training with 10 random seeds gives 54% to 56%.
- **ROC-AUC is 0.74.** If you pick one visit that ended in a closure and one that didn't, the model ranks the closure higher 74% of the time. Guessing gives 50%.
- **Routine visits only:** 50% of closures in the top 20% (interval 43% to 59%), ROC-AUC 0.71. This is the harder and fairer test, because a complaint is already a warning by itself.
- **What the improvements added:** the first version's features and settings find 43% on the same corrected data.

### What the results mean

**The model is good at ordering.** A restaurant in the top 20% is about 5 times as likely to be closed as one in the rest (7.4% against 1.5%). An inspector who follows the list finds more than half of the closures in a fifth of the visits.

**It can't tell you that one particular restaurant will be closed.** Even in the top 20%, about 93 of 100 visits don't end in a closure. High risk means "go here first", not "this place will fail".

**Accuracy is the wrong score here.** Always answering "Pass" would be right 93% of the time and find no closures. That's why the results count closures found.

**The data limits how much better this can get:**
- About half of the closures in the test data (51%) were at restaurants with no earlier closure or conditional pass, and 20% were at restaurants on their first visit. The model learns from history, and here there was no warning in it.
- The records say what happened at past visits. They don't say what changed since, such as a new cook, a broken fridge or pests.
- With so few closures there isn't much to learn from.

**What the model relies on most** is the number of earlier closures, followed by the type of visit and the recent number of violations. Restaurants that were closed before were closed again in 10% of their test visits, compared with 2% for the others. This is a pattern, and it doesn't explain why a restaurant gets closed.

## What went wrong in the first version

The first version treated every row as one inspection. For 2020–2023 that meant a visit with 6 violations looked like 6 inspections on the same day, all with the same result. When the model looked at "the last 3 inspections", it was often looking at **the visit it was supposed to predict**, so it already saw the answer.

That's why closures looked easy to predict: 0.83 precision, 0.24 recall and 0.38 F1. Splitting the data by time didn't prevent it, because the repeated rows sat next to each other on the same date. Removing duplicates didn't either, because the rows weren't exact copies: each one listed a different violation.

All scores in `XGBoost_RF_training_final.ipynb` are affected, including the comparison of Random Forest, XGBoost and KNN. The notebook stays in the repository as a record of the first version.

## Limitations and next steps

- The dashboard still runs the first version's saved models. The corrected model isn't connected to it yet.
- A closure is only recorded when an inspector visits, so the model learns from where inspectors went. The test shows how well it orders visits that did happen.
- Restaurants are matched by name and address. A new name or a different spelling starts a new history.
- The text of the violation descriptions isn't used yet and could add information.
- Outside data such as complaints, ownership changes or building age might give a warning where history can't.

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
│   ├── clean/               # Cleaned and merged data; Merged_non_null_dataset.csv feeds the final model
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
git clone https://github.com/Karthisuresh19/HealthScore-Predictor.git
cd HealthScore-Predictor
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirement.txt
```

To reproduce the results, run `notebooks/Model/closure_risk_fixed.ipynb`. The cleaned data it needs is already in the repository. The numbers above come from **scikit-learn 1.8.0** (`pip install scikit-learn==1.8.0`). With another version the notebook can pick a slightly different model: 1.9.1 gave 51%, which is still inside the interval.

The other notebooks belong to the first version. See `notebooks/README.md` for what each one does.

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
