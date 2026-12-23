"""Shared scoring logic used by the API and the Streamlit app."""
import joblib
import pandas as pd

INC, SPEND = "Annual Income (k$)", "Spending Score (1-100)"

def load(path="model.joblib"):
    return joblib.load(path)

def assign(df, m):
    """Drop unusable rows, clip outliers, scale and predict."""
    out = df.copy()
    for c in m["features"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.replace([float("inf"), float("-inf")], float("nan")).dropna(subset=m["features"])
    if out.empty:
        return out.assign(Cluster=[], Segment=[])
    X = out[m["features"]].clip(m["low"], m["high"], axis=1)
    out["Cluster"] = m["model"].predict(m["scaler"].transform(X))
    out["Segment"] = out["Cluster"].map(m["names"])
    return out
