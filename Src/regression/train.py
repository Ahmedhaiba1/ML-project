"""Regression (ADR): baseline vs tuned XGBoost, LightGBM and Ridge, one final test, saved model.

Run from the project folder:  python main.py train --task regression --model xgboost   (or lightgbm, ridge, all)
The steps are the same as in the regression notebooks, which also contain the extra checks
(feature lists, permutation importance, year check).
"""
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate, train_test_split
from xgboost import XGBRegressor

from Src.data.cleaning import PROJECT_DIR, RANDOM_STATE, load_clean
from Src.regression.price_model import FEATURES, TARGET, PriceModel

FOLDS = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)       # the same 5 folds for every model
SCORING = {"MAE": "neg_mean_absolute_error", "RMSE": "neg_root_mean_squared_error", "R2": "r2"}


def xgb(**settings):
    return XGBRegressor(random_state=RANDOM_STATE, n_jobs=-1, **settings)


def lgbm(**settings):
    return LGBMRegressor(random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1, **settings)


# every model: its label, file names, baseline, starting point of the search, search space and search type
MODELS = {
    "xgboost": {
        "label": "XGBoost", "prefix": "xgb", "file": "xgboost_regressor.joblib", "scale": False,
        "baseline": xgb, "start": xgb, "grid": False,
        "space": {"model__n_estimators": randint(200, 700),
                  "model__learning_rate": loguniform(0.02, 0.3),
                  "model__max_depth": randint(3, 10),
                  "model__min_child_weight": randint(1, 10),
                  "model__subsample": uniform(0.6, 0.4),
                  "model__colsample_bytree": uniform(0.5, 0.5),
                  "model__reg_lambda": loguniform(0.1, 20)},
    },
    "lightgbm": {
        "label": "LightGBM", "prefix": "lgbm", "file": "lightgbm_regressor.joblib", "scale": False,
        "baseline": lgbm, "start": lambda: lgbm(subsample_freq=1), "grid": False,
        "space": {"model__n_estimators": randint(200, 800),
                  "model__learning_rate": loguniform(0.02, 0.3),
                  "model__num_leaves": randint(15, 128),
                  "model__max_depth": [-1, 6, 8, 10, 12],
                  "model__min_child_samples": randint(5, 50),
                  "model__subsample": uniform(0.6, 0.4),
                  "model__colsample_bytree": uniform(0.5, 0.5),
                  "model__reg_lambda": loguniform(0.1, 20)},
    },
    "ridge": {
        "label": "Ridge", "prefix": "ridge", "file": "ridge_regressor.joblib", "scale": True,
        "baseline": Ridge, "start": Ridge, "grid": True,             # one setting only -> try every value
        "space": {"model__alpha": np.logspace(-3, 3, 13)},
    },
}


def split_data():
    """Cleaned bookings -> 80% train / 20% test (the test set is used once, at the end)."""
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def cv_scores(model, X_train, y_train):
    r = cross_validate(model, X_train, y_train, cv=FOLDS, scoring=SCORING)
    return {"MAE": round(float(-r["test_MAE"].mean()), 2),
            "RMSE": round(float(-r["test_RMSE"].mean()), 2),
            "R2": round(float(r["test_R2"].mean()), 3)}


def train(name):
    """Baseline vs tuned (5-fold CV), final test once, save the model and the result tables."""
    cfg = MODELS[name]
    label, prefix = cfg["label"], cfg["prefix"]
    out_dir = PROJECT_DIR / "outputs" / "regression" / name
    model_file = PROJECT_DIR / "artifacts" / "regression" / cfg["file"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data()
    print(f"\n=== {label} regression | train {X_train.shape} | test {X_test.shape}")

    # baselines: always guess the average, and the model with its default settings
    results = {"Always guess the average": cv_scores(DummyRegressor(strategy="mean"), X_train, y_train),
               f"{label} (baseline)": cv_scores(PriceModel(cfg["baseline"](), scale=cfg["scale"]), X_train, y_train)}

    # tuning: 30 random settings (Ridge: grid of 13 alphas) x 5 folds, best chosen by RMSE
    estimator = PriceModel(cfg["start"](), scale=cfg["scale"])
    if cfg["grid"]:
        search = GridSearchCV(estimator, cfg["space"], cv=FOLDS, scoring=SCORING, refit="RMSE", n_jobs=1)
    else:
        search = RandomizedSearchCV(estimator, cfg["space"], n_iter=30, cv=FOLDS, scoring=SCORING,
                                    refit="RMSE", random_state=RANDOM_STATE, n_jobs=1)
    t0 = time.time()
    search.fit(X_train, y_train)
    search_time = time.time() - t0
    final_model = search.best_estimator_
    best_params = {k.replace("model__", ""): (int(v) if isinstance(v, (int, np.integer)) else round(float(v), 4))
                   for k, v in search.best_params_.items()}
    print(f"Search took {search_time:.0f}s | best settings: {best_params}")

    i = search.best_index_
    results[f"{label} (tuned)"] = {"MAE": round(float(-search.cv_results_["mean_test_MAE"][i]), 2),
                                   "RMSE": round(float(-search.cv_results_["mean_test_RMSE"][i]), 2),
                                   "R2": round(float(search.cv_results_["mean_test_R2"][i]), 3)}
    table = pd.DataFrame(results).T
    table.to_csv(out_dir / f"{prefix}_baseline_vs_tuned.csv")
    print(table)

    # every setting tried, with its CV scores and fit time (best first)
    tried = pd.DataFrame(search.cv_results_["params"]).rename(columns=lambda c: c.replace("model__", ""))
    tried["CV MAE"] = -search.cv_results_["mean_test_MAE"]
    tried["CV RMSE"] = -search.cv_results_["mean_test_RMSE"]
    tried["CV R2"] = search.cv_results_["mean_test_R2"]
    tried["fit_time_s"] = search.cv_results_["mean_fit_time"]
    tried.round(4).sort_values("CV RMSE").to_csv(out_dir / f"{prefix}_tuning_results.csv", index=False)

    # final test: the 20% test set, used once
    pred = final_model.predict(X_test)
    mse = mean_squared_error(y_test, pred)
    test_results = pd.DataFrame([{"model": f"{label} (tuned)", "MAE": round(mean_absolute_error(y_test, pred), 2),
                                  "MSE": round(mse, 1), "RMSE": round(mse ** 0.5, 2),
                                  "R2": round(r2_score(y_test, pred), 3),
                                  "tuning_time_s": round(search_time), "refit_time_s": round(search.refit_time_, 1)}])
    test_results.to_csv(out_dir / f"{prefix}_test_results.csv", index=False)
    print(test_results.to_string(index=False))

    # overfitting check: training score vs test score
    train_pred = final_model.predict(X_train)
    print(f"Train RMSE {mean_squared_error(y_train, train_pred) ** 0.5:.2f} | Test RMSE {mse ** 0.5:.2f}")

    # save the model, load it back and check it gives the same predictions
    joblib.dump({"model": final_model, "features": FEATURES, "target": TARGET, "best_params": best_params,
                 "rule": "Complementary -> 0; negative prices -> 0"}, model_file)
    loaded = joblib.load(model_file)["model"]
    print("Saved to", model_file, "| same predictions after loading:", np.allclose(loaded.predict(X_test), pred))
    return test_results
