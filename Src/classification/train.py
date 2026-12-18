"""Classification (IsCanceled): baseline vs tuned Gradient Boosting, Random Forest and MLP,
threshold chosen on out-of-fold training predictions, PCA / LDA comparison, one final test, saved model.

Run from the project folder:  python main.py train --task classification --model gradient_boosting
(or random_forest, mlp, all). The steps are the same as in the classification notebooks, which also contain
the extra checks (permutation importance, year and country checks).
"""
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from Src.data.cleaning import PROJECT_DIR, RANDOM_STATE, load_clean

warnings.filterwarnings("ignore", category=UserWarning)

# The 22 features (known when the booking is confirmed)
# Never used (the outcome, or known only later): ReservationStatus, ReservationStatusDate,
# AssignedRoomType, BookingChanges, RequiredCarParkingSpaces, TotalOfSpecialRequests
# Left out: ADR (no gain), ArrivalDateYear (future years are never seen in training)
NUMBER_COLUMNS = ["LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
                  "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
                  "IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled",
                  "DaysInWaitingList"]
CATEGORY_COLUMNS = ["ArrivalDateMonth", "Meal", "Country", "MarketSegment", "DistributionChannel",
                    "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType"]
FEATURES = NUMBER_COLUMNS + CATEGORY_COLUMNS
TARGET = "IsCanceled"

FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)   # the same 5 folds for every model
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def code_categories(columns):
    """Numbers as they are, categories as number codes (tree models)."""
    numbers = [c for c in columns if c not in CATEGORY_COLUMNS]
    categories = [c for c in columns if c in CATEGORY_COLUMNS]
    prep = ColumnTransformer([
        ("num", "passthrough", numbers),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categories),
    ])
    return prep, numbers, categories


def gb_model(columns=FEATURES, **settings):
    """HistGradientBoosting, told which columns are categories, with balanced class weights."""
    prep, numbers, categories = code_categories(columns)
    is_category = [False] * len(numbers) + [True] * len(categories)
    model = HistGradientBoostingClassifier(class_weight="balanced", categorical_features=is_category,
                                           random_state=RANDOM_STATE, **settings)
    return Pipeline([("prep", prep), ("model", model)])


def rf_model(columns=FEATURES, **settings):
    """Random Forest with balanced class weights."""
    prep, _, _ = code_categories(columns)
    model = RandomForestClassifier(class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, **settings)
    return Pipeline([("prep", prep), ("model", model)])


def mlp_model(columns=FEATURES, reduce=None, **settings):
    """Numbers scaled, categories one-hot (values seen fewer than 20 times grouped), optional PCA / LDA, then the MLP."""
    numbers = [c for c in columns if c not in CATEGORY_COLUMNS]
    categories = [c for c in columns if c in CATEGORY_COLUMNS]
    prep = ColumnTransformer([
        ("num", StandardScaler(), numbers),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False),
         categories),
    ])
    steps = [("prep", prep)]
    if reduce is not None:
        steps.append(("reduce", reduce))
    steps.append(("model", MLPClassifier(early_stopping=True, max_iter=300, random_state=RANDOM_STATE, **settings)))
    return Pipeline(steps)


# every model: label, file names, builder, search space and how many searches run at once
MODELS = {
    "gradient_boosting": {
        "label": "Gradient Boosting", "prefix": "gb", "file": "gradient_boosting_classifier.joblib",
        "build": gb_model, "weighted": False, "jobs": 1, "digits": 4,
        "space": {"model__learning_rate": loguniform(0.02, 0.3),
                  "model__max_iter": randint(100, 1000),
                  "model__max_leaf_nodes": randint(15, 128),
                  "model__min_samples_leaf": randint(5, 80),
                  "model__l2_regularization": loguniform(1e-3, 10)},
    },
    "random_forest": {
        "label": "Random Forest", "prefix": "rf", "file": "random_forest_classifier.joblib",
        "build": rf_model, "weighted": False, "jobs": 1, "digits": 6,
        "space": {"model__n_estimators": randint(200, 600),
                  "model__max_depth": [None, 10, 15, 20, 30],
                  "model__min_samples_leaf": randint(1, 10),
                  "model__max_features": ["sqrt", 0.3, 0.5]},
    },
    "mlp": {
        "label": "MLP", "prefix": "mlp", "file": "mlp_classifier.joblib",
        "build": mlp_model, "weighted": True, "jobs": -1, "digits": 6,      # MLP has no class_weight: balanced sample weights
        "space": {"model__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (128, 64), (64, 64)],
                  "model__activation": ["relu", "tanh"],
                  "model__alpha": loguniform(1e-5, 1e-1),
                  "model__learning_rate_init": loguniform(1e-4, 1e-2),
                  "model__batch_size": [64, 128, 256]},
    },
}


def split_data():
    """Cleaned bookings -> stratified 80% train / 20% test (the test set is used once, at the end)."""
    df = load_clean()
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)


def cv_scores(model, X_train, y_train, weights=None):
    params = {"model__sample_weight": weights} if weights is not None else None
    r = cross_validate(model, X_train, y_train, cv=FOLDS, scoring=METRICS, params=params)
    return {m: round(float(r["test_" + m].mean()), 3) for m in METRICS}


def pca_lda_comparison(name, best_params, tuned_scores, X_train, y_train, weights):
    """Original features vs PCA (95% of the variance) vs LDA (1 component), same tuned settings and folds."""
    if name == "mlp":
        pca = mlp_model(reduce=PCA(n_components=0.95, random_state=RANDOM_STATE), **best_params)
        lda = mlp_model(reduce=LinearDiscriminantAnalysis(n_components=1), **best_params)
    else:
        # PCA and LDA need scaled numbers and one-hot categories
        prep = ColumnTransformer([
            ("num", Pipeline([("fill_blanks", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
             NUMBER_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100, sparse_output=False),
             CATEGORY_COLUMNS),
        ])

        def reduced(step):
            model = HistGradientBoostingClassifier(class_weight="balanced", random_state=RANDOM_STATE, **best_params)
            return Pipeline([("prep", prep), ("reduce", step), ("model", model)])

        pca = reduced(PCA(n_components=0.95, random_state=RANDOM_STATE))
        lda = reduced(LinearDiscriminantAnalysis(n_components=1))
    return pd.DataFrame({"Original (tuned)": tuned_scores,
                         "PCA (95%)": cv_scores(pca, X_train, y_train, weights),
                         "LDA (1 component)": cv_scores(lda, X_train, y_train, weights)}).T


def train(name):
    """Baseline vs tuned (5-fold CV), threshold, PCA / LDA, final test once, save the model and the tables."""
    cfg = MODELS[name]
    label, prefix = cfg["label"], cfg["prefix"]
    out_dir = PROJECT_DIR / "outputs" / "classification" / name
    model_file = PROJECT_DIR / "artifacts" / "classification" / cfg["file"]
    out_dir.mkdir(parents=True, exist_ok=True)
    model_file.parent.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test = split_data()
    weights = compute_sample_weight("balanced", y_train) if cfg["weighted"] else None
    print(f"\n=== {label} classification | train {X_train.shape} | test {X_test.shape}")

    # baselines: always guess "cancelled", and the model with its default settings
    results = {"Always guess cancelled": cv_scores(DummyClassifier(strategy="constant", constant=1), X_train, y_train),
               f"{label} (baseline)": cv_scores(cfg["build"](), X_train, y_train, weights)}

    # tuning: 30 random settings x 5 folds, best chosen by F1
    search = RandomizedSearchCV(cfg["build"](), cfg["space"], n_iter=30, cv=FOLDS, scoring=METRICS, refit="f1",
                                random_state=RANDOM_STATE, n_jobs=cfg["jobs"])
    fit_params = {"model__sample_weight": weights} if weights is not None else {}
    t0 = time.time()
    search.fit(X_train, y_train, **fit_params)
    search_time = time.time() - t0
    final_model = search.best_estimator_
    best_params = {}
    for k, v in search.best_params_.items():
        if isinstance(v, np.integer):
            v = int(v)
        elif isinstance(v, (float, np.floating)):
            v = round(float(v), cfg["digits"])      # same rounding as in the notebook
        best_params[k.replace("model__", "")] = v
    print(f"Search took {search_time:.0f}s | best settings: {best_params}")

    i = search.best_index_
    results[f"{label} (tuned)"] = {m: round(float(search.cv_results_["mean_test_" + m][i]), 3) for m in METRICS}
    table = pd.DataFrame(results).T
    table.to_csv(out_dir / f"{prefix}_baseline_vs_tuned.csv")
    print(table)

    # every setting tried, with its CV scores and fit time (best first)
    tried = pd.DataFrame(search.cv_results_["params"]).rename(columns=lambda c: c.replace("model__", ""))
    for m in METRICS:
        tried["CV " + m] = search.cv_results_["mean_test_" + m]
    tried["fit_time_s"] = search.cv_results_["mean_fit_time"]
    tried.round(4).sort_values("CV f1", ascending=False).to_csv(out_dir / f"{prefix}_tuning_results.csv", index=False)

    # threshold: best F1 between 0.30 and 0.80 on out-of-fold training predictions (never the test set)
    proba_oof = cross_val_predict(final_model, X_train, y_train, cv=FOLDS, method="predict_proba",
                                  params=fit_params or None)[:, 1]
    rows = []
    for t in np.round(np.arange(0.30, 0.801, 0.01), 2):
        pred = proba_oof >= t
        rows.append({"threshold": t, "precision": precision_score(y_train, pred),
                     "recall": recall_score(y_train, pred), "f1": f1_score(y_train, pred)})
    thresholds = pd.DataFrame(rows).round(3)
    threshold = float(thresholds.loc[thresholds["f1"].idxmax(), "threshold"])
    thresholds.to_csv(out_dir / f"{prefix}_thresholds.csv", index=False)
    print("Chosen threshold (best out-of-fold F1):", threshold)

    # PCA and LDA (the spec asks for at least 2 models: Gradient Boosting and MLP)
    if name in ("gradient_boosting", "mlp"):
        pca_lda = pca_lda_comparison(name, best_params, results[f"{label} (tuned)"], X_train, y_train, weights)
        pca_lda.to_csv(out_dir / f"{prefix}_pca_lda.csv")
        print(pca_lda)

    # final test: the 20% test set, used once, with the chosen threshold
    proba = final_model.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    test_results = pd.DataFrame([{
        "model": f"{label} (tuned)", "threshold": threshold,
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(precision_score(y_test, pred), 3),
        "recall": round(recall_score(y_test, pred), 3),
        "f1": round(f1_score(y_test, pred), 3),
        "roc_auc": round(roc_auc_score(y_test, proba), 3),
        "pr_auc": round(average_precision_score(y_test, proba), 3),
        "tuning_time_s": round(search_time),
        "refit_time_s": round(search.refit_time_, 1),
    }])
    test_results.to_csv(out_dir / f"{prefix}_test_results.csv", index=False)
    print(test_results.to_string(index=False))
    print("Confusion matrix (test):\n", confusion_matrix(y_test, pred))

    # overfitting check: training score vs test score (same threshold)
    train_proba = final_model.predict_proba(X_train)[:, 1]
    print(f"Train F1 {f1_score(y_train, train_proba >= threshold):.3f} | Test F1 {f1_score(y_test, pred):.3f}")

    # save the model with its threshold, load it back and check it gives the same predictions
    joblib.dump({"model": final_model, "features": FEATURES, "target": TARGET, "threshold": threshold,
                 "best_params": best_params}, model_file)
    loaded = joblib.load(model_file)["model"]
    print("Saved to", model_file, "| same predictions after loading:",
          np.allclose(loaded.predict_proba(X_test)[:, 1], proba))
    return test_results
