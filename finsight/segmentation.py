"""Unsupervised behavioural segmentation (churn label is NOT used to form the clusters)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def fit_segments(df: pd.DataFrame, k_range=range(3, 7)):
    X = df[C.SEGMENT_FEATURES]
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    rng = np.random.default_rng(C.RANDOM_STATE)
    sample = rng.choice(len(Z), size=min(4000, len(Z)), replace=False)
    scores = {}
    for k in k_range:
        km = KMeans(k, n_init=10, random_state=C.RANDOM_STATE).fit(Z)
        scores[k] = float(silhouette_score(Z[sample], km.labels_[sample]))
    best_k = max(scores, key=scores.get)
    km = KMeans(best_k, n_init=20, random_state=C.RANDOM_STATE).fit(Z)
    pca = PCA(2, random_state=C.RANDOM_STATE).fit(Z)
    return Pipeline([("scale", scaler), ("km", km)]), pca, scores


def label_segments(df: pd.DataFrame, labels: np.ndarray) -> dict[int, str]:
    """Name each cluster by its most distinctive features (largest |z| vs. the population)."""
    z = (df.groupby(labels)[C.SEGMENT_FEATURES].mean() - df[C.SEGMENT_FEATURES].mean()) / df[C.SEGMENT_FEATURES].std()
    names = {}
    for seg, row in z.iterrows():
        top = row.abs().sort_values(ascending=False).index[:2]
        parts = [("High " if row[f] > 0 else "Low ") + f.replace("_", " ") for f in top]
        names[int(seg)] = f"S{seg}: " + " / ".join(parts)
    return names


def profile(df: pd.DataFrame, labels: np.ndarray, names: dict[int, str]) -> pd.DataFrame:
    d = df.assign(Segment=pd.Series(labels, index=df.index).map(names))
    prof = d.groupby("Segment").agg(
        Customers=("Churn", "size"), Churn_rate=("Churn", "mean"),
        Avg_Trans_Amt=("Total_Trans_Amt", "mean"), Avg_Trans_Ct=("Total_Trans_Ct", "mean"),
        Avg_Credit_Limit=("Credit_Limit", "mean"), Avg_Revolving_Bal=("Total_Revolving_Bal", "mean"),
        Avg_Tenure_Months=("Months_on_book", "mean"), Avg_Products=("Total_Relationship_Count", "mean"),
    ).reset_index()
    prof["Share"] = prof["Customers"] / prof["Customers"].sum()
    return prof.sort_values("Churn_rate", ascending=False).reset_index(drop=True)
