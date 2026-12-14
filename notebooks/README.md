# Notebooks guide

The project went through two modelling phases:

1. **Binary pass/fail** (`failFlag`): an earlier approach on the encoded dataset. It tried SMOTE and GAN oversampling to deal with class imbalance.
2. **3-class rating** (`facility_rating_status`): the final approach, trained on `data/clean/model_dataset.csv`.

**Start here:**
- `Process_Notebook.ipynb`: the project write-up, from motivation through results and limitations.
- `Model/XGBoost_RF_training_final.ipynb`: the final modelling. **All reported results come from this notebook.**

The other model notebooks are earlier tests. They're kept as a record of what was tried, but their numbers aren't the project's results; some use random splits, which leak future information.

## Run order for the final results

1. **`Data_cleaning_final.ipynb`**: reads the raw files in `data/raw/` and writes `data/clean/Merged_non_null_dataset.csv`.
2. **`Model/XGBoost_RF_training_final.ipynb`**: builds the history features. It writes `data/clean/model_dataset.csv` (the modelling set) and `data/clean/dataset_visualization.csv`, then trains and evaluates every model and saves `random_forest_multiclass.pkl`. Run its cells in order.
3. **`Process_Notebook.ipynb`**: loads the dataset and the saved Random Forest for the write-up and plots.

The outputs of each step are already committed, so you can start at any step.

## Data preparation

| Notebook | What it does | Status |
|---|---|---|
| `Data_cleaning_final.ipynb` | Cleans the 2020–2023 and 2024–present inspection data, merges the two, imputes nulls and runs EDA | **Final** |
| `googlePlacesScarpper.ipynb` | Collects restaurant data from Google Places | Data source |
| `DataCleaning/dataCleaning.ipynb` | Cleaning functions, feature engineering, encoding, and matching inspections to Google Places records. Produces `encoded/HealthInspectionsEncoded.csv` and `Visualization_HealthInspections.csv` | Used by the binary phase and the backend |
| `DataCleaning/dataBuild.ipynb` | Splits the data into train, validation and test sets, and builds the SMOTE and GAN oversampled training sets | Binary phase |
| `DataCleaning/imputeNullValuev1.1.ipynb` | Early null-imputation experiments with quick baseline models (LR, DT, KNN, RF, XGBoost) | Early exploration |

## Modelling

| Notebook | What it does | Status |
|---|---|---|
| `Model/XGBoost_RF_training_final.ipynb` | Final 3-class modelling on a time-based split: XGBoost, Random Forest and KNN, with class weights, tuning, and under- and oversampling. Saves the final RF and XGBoost models and their metrics | **Final**: the Random Forest is the chosen model |
| `Model/XGBoost_Multiclass_Training_ROC.ipynb` | 3-class XGBoost with ROC and precision-recall curves, on a random split. Produced the `*_20260115_000350.pkl` files the backend loads | Test |
| `Model/RandomForest_KNN_Train.ipynb` | Binary RF and KNN on the original, SMOTE and GAN training sets | Test, binary phase |
| `Model/XGBoost_Training.ipynb` | Binary XGBoost using `scale_pos_weight`. Produced `xgboost_tuned_scaleweight.pkl`, which the backend loads | Test, binary phase |
| `Model/XGBoost_Validation.ipynb` | Checks that binary XGBoost model on the test set | Test, binary phase |

## Notes

- These notebooks contain absolute paths from a teammate's machine, such as `/Users/deepaktalwar/...` or `C:/Users/lkneh/...`. Change the paths to relative ones before running them:
  - `DataCleaning/dataCleaning.ipynb`
  - `Model/XGBoost_Multiclass_Training_ROC.ipynb`
  - `Model/XGBoost_Training.ipynb`
  - `Model/XGBoost_Validation.ipynb`

  The three notebooks in the run order above use relative paths and need no changes.
