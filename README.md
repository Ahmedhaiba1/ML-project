# City Hotel Booking Demand: Regression, Classification and Clustering

CSE382 Introduction to Machine Learning, end-to-end project on the City Hotel (H2) dataset
(79,330 bookings, 31 variables; António, de Almeida and Nunes, 2019).

- **Regression:** predict the average daily rate (`ADR`)
- **Classification:** predict whether a booking will be canceled (`IsCanceled`)
- **Clustering:** find booking / customer segments without using any outcome

**GitHub repository:** https://github.com/Ahmedhaiba1/ML-project
**Submitted commit SHA:** `b09422aaf57dff3b592c823f0aeb03e534f86647`

## Team

| Member | Main work |
|---|---|
| Ahmed Mohamed | Ridge regression, Agglomerative clustering |
| Jana Mohamed | Random Forest classification, GMM and DBSCAN clustering, leakage audit and duplicate analysis |
| Maya Hany | XGBoost regression, Gradient Boosting classification and its PCA / LDA |
| Nathalie Amgad | LightGBM regression, MLP classification and its PCA / LDA |
| Omar Mohamed | K-Means and Agglomerative clustering, shared clustering setup, application |

## Project structure

```
ML-project/
├── main.py                 command line: analyze, train, cluster, app
├── app.py                  Streamlit web app (page menu and booking form)
├── app_core.py             loads the saved models and results for the app
├── app_pages/              the 8 app pages
├── .streamlit/config.toml  app colours
├── requirements.txt        exact package versions
├── data/H2.csv             the dataset
├── Src/
│   ├── data/cleaning.py            shared cleaning used by every model and the app
│   ├── regression/price_model.py   ADR features and preprocessing + model wrapper
│   ├── regression/train.py         XGBoost, LightGBM, Ridge
│   ├── classification/train.py     Gradient Boosting, Random Forest, MLP, PCA / LDA
│   ├── clustering/common.py        clustering features, preprocessor, scores, size rule
│   └── clustering/train.py         K-Means, Agglomerative, GMM, DBSCAN
├── outputs/                result tables and figures (EDA, every model)
│   ├── eda.py                      data checks and EDA plots
│   └── inspect_duplicates.py, inspect_suspicious.py   extra data checks for the leakage audit
├── artifacts/              saved models (created by main.py, not included in the ZIP)
├── notebooks/              exploration notebooks (supplementary only)
└── report/                 final project report (PDF)
```

## Setup

Python 3.12 or newer (tested with Python 3.14). From the project folder:

```
python -m venv .venv
.venv\Scripts\activate          (Windows)
source .venv/bin/activate       (macOS / Linux)
pip install -r requirements.txt
```

## Run commands

```
python main.py analyze                                         data checks and EDA plots -> outputs/eda
python main.py train --task regression --model xgboost         or lightgbm, ridge, all
python main.py train --task classification --model gradient_boosting   or random_forest, mlp, all
python main.py cluster --algorithm kmeans                      or agglomerative, gmm, dbscan, all
python main.py app                                             open the web app
```

Each `train` and `cluster` run does the baseline, the hyperparameter search (5-fold cross-validation on
the training data only), one final test, and saves the model to `artifacts/` and the tables and
figures to `outputs/`.

## Reproducing the saved models

Trained models are not included in the ZIP. To create every model (about 35 minutes in total):

```
python main.py train --task regression --model all
python main.py train --task classification --model all
python main.py cluster --algorithm all
```

The app only needs the three selected models, which is faster:

```
python main.py train --task regression --model xgboost
python main.py train --task classification --model gradient_boosting
python main.py cluster --algorithm kmeans
```

Then start the app with `python main.py app` (it opens at http://localhost:8501).
The app loads the saved files only; it never retrains.

## Shared setup

- **Cleaning** (`Src/data/cleaning.py`): exact duplicates removed; missing Children set to 0; extra spaces
  removed; NULL Agent / Company kept as "None"; 0-night stays, bookings with 0 adults, ADR below 0 or above
  500 and more than 4 babies removed. 79,330 -> 52,820 bookings.
- **Split:** 80% train / 20% test (stratified for classification), `random_state=42` everywhere.
- **Model selection:** 5-fold cross-validation on the training set; the test set is used once per final model.
- **Selection rules:** regression = lowest CV RMSE; classification = highest CV F1, then ROC-AUC;
  clustering = no cluster under 1% or over 90%, then the lowest Davies-Bouldin.

## Results (selected models)

| Task | Selected model | Test result |
|---|---|---|
| Regression (ADR) | XGBoost (tuned) | MAE 8.39, RMSE 14.48, R² 0.879 |
| Classification (IsCanceled) | Gradient Boosting (tuned, threshold 0.51) | F1 0.658, recall 0.816, ROC-AUC 0.852 |
| Clustering | K-Means, k = 3 | Silhouette 0.193, Davies-Bouldin 1.601 |

The full comparison of every model (baseline vs tuned, test results, PCA / LDA, training times) is in
`outputs/` and in the report.

## Notebooks

The notebooks in `notebooks/` are the exploration behind each model (one per model, plus two feature
tests). The final implementation is the code in `Src/`, run through `main.py` and the app.
