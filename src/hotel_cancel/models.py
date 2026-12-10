"""Model factories and evaluation helpers."""
from __future__ import annotations

import time

import numpy as np
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config as C
from .data import TopN


def catboost(**kw) -> CatBoostClassifier:
    params = dict(iterations=300, learning_rate=0.05, depth=6, eval_metric="AUC",
                  random_seed=C.SEED, verbose=0, allow_writing_files=False, thread_count=-1)
    params.update(kw)
    return CatBoostClassifier(**params)


def fit_catboost(model, X, y, X_val=None, y_val=None, cat_features=None, sample_weight=None):
    cats = cat_features if cat_features is not None else [c for c in X.columns if X[c].dtype == object]
    eval_set = (X_val, y_val) if X_val is not None else None
    model.fit(X, y, cat_features=cats, eval_set=eval_set, sample_weight=sample_weight)
    return model


def sklearn_models():
    """Rivals on identical features. Categorical handling differs by algorithm."""
    ordinal = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), C.CAT_FEATURES)],
        remainder="passthrough")
    onehot = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), C.CAT_FEATURES),
         ("num", StandardScaler(), C.NUM_FEATURES)])
    n_cat = len(C.CAT_FEATURES)
    return {
        "Logistic Regression": make_pipeline(TopN(), onehot, LogisticRegression(max_iter=3000, C=1.0)),
        "HistGradientBoosting": make_pipeline(
            TopN(), ordinal, HistGradientBoostingClassifier(
                categorical_features=list(range(n_cat)), max_iter=300, learning_rate=0.05,
                random_state=C.SEED)),
        "Random Forest": make_pipeline(
            TopN(), ordinal, RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                            random_state=C.SEED)),
    }


def fit_all(X_tr, y_tr, X_ev, catboost_kw=None):
    """Fit CatBoost + 3 rivals, return {name: (scores_on_X_ev, fit_seconds)}."""
    out = {}
    t = time.time()
    cb = fit_catboost(catboost(**(catboost_kw or {})), X_tr, y_tr, cat_features=C.CAT_FEATURES)
    out["CatBoost"] = (cb.predict_proba(X_ev)[:, 1], time.time() - t)
    for name, m in sklearn_models().items():
        t = time.time()
        m.fit(X_tr, y_tr)
        out[name] = (m.predict_proba(X_ev)[:, 1], time.time() - t)
    return out, cb


def bootstrap_auc(y, p, n=1000, seed=C.SEED, weight=None):
    """95% bootstrap interval for ROC-AUC."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    idx = np.arange(len(y))
    vals = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if y[b].min() == y[b].max():
            continue
        vals.append(roc_auc_score(y[b], p[b], sample_weight=None if weight is None else weight[b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def scores(y, p, weight=None):
    return dict(auc=float(roc_auc_score(y, p, sample_weight=weight)),
                pr_auc=float(average_precision_score(y, p, sample_weight=weight)))


def best_fbeta_threshold(y, p, beta=0.5, grid=np.arange(0.05, 0.91, 0.01)):
    """Threshold maximising F-beta (beta < 1 weights precision: false alarms cost more)."""
    y, p = np.asarray(y), np.asarray(p)
    best = (0, None)
    rows = []
    for t in grid:
        flag = p >= t
        tp = (flag & (y == 1)).sum()
        prec = tp / max(flag.sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        f = (1 + beta**2) * prec * rec / max(beta**2 * prec + rec, 1e-9)
        rows.append((round(float(t), 2), prec, rec, f))
        if f > best[0]:
            best = (f, round(float(t), 2))
    return best[1], rows


def tune_final_iterations(X_tr, y_tr, X_va, y_va, od_wait=200):
    """Early-stop the tuned CatBoost on validation; returns (model, best_iteration)."""
    m = fit_catboost(catboost(iterations=1000, early_stopping_rounds=od_wait, **C.BEST_PARAMS),
                     X_tr, y_tr, X_va, y_va, cat_features=C.CAT_FEATURES)
    return m, m.get_best_iteration() + 1


def train_final(train_df, val_df, X_tr, X_va, cache=True):
    """Final model: tuned settings, early-stopped tree count, refit on train + validation
    (arrivals Jul 2015 - Dec 2016). Cached to results/final_model.cbm."""
    import pandas as pd
    path = C.RESULTS_DIR / "final_model.cbm"
    if cache and path.exists():
        m = catboost()
        m.load_model(str(path))
        return m
    _, n_trees = tune_final_iterations(X_tr, train_df[C.TARGET], X_va, val_df[C.TARGET])
    X = pd.concat([X_tr, X_va])
    y = pd.concat([train_df[C.TARGET], val_df[C.TARGET]])
    m = fit_catboost(catboost(iterations=n_trees, **C.BEST_PARAMS), X, y, cat_features=C.CAT_FEATURES)
    C.RESULTS_DIR.mkdir(exist_ok=True)
    m.save_model(str(path))
    return m
