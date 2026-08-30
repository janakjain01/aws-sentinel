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
