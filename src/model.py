"""Train, persist and load the severity model.

The split is by STATION, never by row: training and testing on different hours
of the same station leaks that station's fault signature into the test set.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURE_PREFIXES = ("z_", "nz_", "nbr_", "d1_", "rs_", "shift_")
# iso_score is deliberately excluded: the unsupervised score added nothing
# measurable, and the live engine would have to fit a forest per station per pass.
DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "severity_model.joblib")
THRESHOLD = 0.40          # chosen on held-out stations by best F1


def feature_columns(df):
    cols = [c for c in df.columns if c.startswith(FEATURE_PREFIXES)]
    return sorted(cols)


def matrix(df, cols):
    X = df.reindex(columns=cols).to_numpy(dtype=np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def train(df, y, train_station_ids, path=DEFAULT_PATH):
    cols = feature_columns(df)
    sel = df["station_id"].isin(train_station_ids).to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                         max_leaf_nodes=63, l2_regularization=1.0,
                                         random_state=0)
    clf.fit(matrix(df[sel], cols), np.asarray(y)[sel])
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    joblib.dump({"model": clf, "features": cols, "threshold": THRESHOLD}, path)
    return clf, cols


def load(path=DEFAULT_PATH):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def score(bundle, df):
    """Fault probability per row. Returns zeros if no model has been trained."""
    if bundle is None:
        return pd.Series(0.0, index=df.index)
    X = matrix(df, bundle["features"])
    return pd.Series(bundle["model"].predict_proba(X)[:, 1], index=df.index)


# ---------------------------------------------------------------- explainability
# The problem statement asks for "explainable AI-based reasoning" and names
# SHAP/LIME as preferable. Both are optional third-party packages; where neither
# is installed we compute occlusion-based local attribution instead, which is
# model-agnostic and needs nothing beyond the fitted estimator: replace one
# feature with its population median, re-score, and the drop in fault
# probability is that feature's contribution to THIS prediction.
def attribute(bundle, df, top_k=3):
    """Per-row feature attribution. Returns a list of (feature, contribution).

    SHAP is used when the package is installed -- the problem statement names it
    as preferable, and it is the stronger method. Where it is absent we compute
    LIME, and if that is absent, occlusion attribution instead: replace one feature 
    with its population median, re-score, and the drop in fault probability is 
    that feature's contribution to THIS prediction. Model-agnostic, needs nothing 
    beyond the fitted estimator, and returns values in the same units, so the 
    dashboard renders either one unchanged.
    """
    if bundle is None or len(df) == 0:
        return [[] for _ in range(len(df))]
    cols = bundle["features"]
    X = matrix(df, cols)

    contrib = try_shap(bundle, df, max_rows=len(df))
    if contrib is None:
        contrib = try_lime(bundle, df, top_k)
        
    if contrib is None:
        base = bundle["model"].predict_proba(X)[:, 1]
        med = np.median(X, axis=0)
        contrib = np.zeros_like(X)
        for j in range(X.shape[1]):
            Xj = X.copy()
            Xj[:, j] = med[j]
            contrib[:, j] = base - bundle["model"].predict_proba(Xj)[:, 1]
    out = []
    for i in range(len(X)):
        order = np.argsort(-np.abs(contrib[i]))[:top_k]
        out.append([(cols[j], round(float(contrib[i, j]), 4)) for j in order
                    if abs(contrib[i, j]) > 1e-4])
    return out


def try_shap(bundle, df, max_rows=2000):
    """SHAP values for these rows, or None if SHAP is not installed.

    Kept as a separate entry point so a deployment that installs shap gets the
    stronger explanation without any other code changing. `attribute()` calls it
    first and falls back on its own.
    """
    if bundle is None or len(df) == 0:
        return None
    try:
        import shap                                        # noqa: F401
    except Exception:
        return None
    try:
        cols = bundle["features"]
        X = matrix(df.head(max_rows), cols)
        expl = shap.TreeExplainer(bundle["model"])
        vals = expl.shap_values(X)
        # Binary classifiers return either one array or a list of two; take the
        # positive class either way.
        if isinstance(vals, list):
            vals = vals[-1]
        vals = np.asarray(vals)
        if vals.ndim == 3:                                 # (rows, features, classes)
            vals = vals[:, :, -1]
        return vals if vals.shape == X.shape else None
    except Exception:
        # A SHAP version whose API differs, or a model it cannot walk. An
        # explanation that crashes the screening pass is worse than a weaker
        # explanation, so this falls back rather than raising.
        return None


def try_lime(bundle, df, top_k=3):
    """LIME values for these rows, or None if LIME is not installed.
    
    Explains the positive class using LimeTabularExplainer.
    """
    if bundle is None or len(df) == 0:
        return None
    try:
        import lime.lime_tabular
    except Exception:
        return None
    try:
        cols = bundle["features"]
        X = matrix(df, cols)
        
        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X,
            feature_names=cols,
            mode='classification'
        )
        
        predict_fn = bundle["model"].predict_proba
        
        contrib = np.zeros_like(X)
        for i in range(len(X)):
            exp = explainer.explain_instance(
                data_row=X[i],
                predict_fn=predict_fn,
                num_features=len(cols)
            )
            # LIME returns list of (feature_idx, weight) for the positive class (1)
            for feat_idx, weight in exp.local_exp[1]:
                contrib[i, feat_idx] = weight
                
        return contrib
    except Exception:
        return None


def explanation_backend(bundle=None):
    """Which attribution path is live. Reported by the API so the dashboard can
    say which one produced the numbers on screen, rather than implying SHAP."""
    try:
        import shap
        return f"shap {getattr(shap, '__version__', '?')}"
    except Exception:
        pass
    try:
        import lime
        return f"lime {getattr(lime, '__version__', '?')}"
    except Exception:
        return "occlusion (shap and lime not installed)"
