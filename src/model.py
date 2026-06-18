"""
A minimal logistic-regression model implemented in NumPy.

Implemented from scratch (rather than via scikit-learn) so that model
parameters can be averaged cleanly across participants -- the parameter vector
is just (weights, bias), which is exactly what Federated Averaging (FedAvg)
needs to combine. The model is the only thing that ever crosses a connector
boundary in this prototype; the training data stays on each provider node.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


class LogisticModel:
    def __init__(self, n_features: int):
        self.w = np.zeros(n_features, dtype=np.float64)
        self.b = 0.0

    def copy(self) -> "LogisticModel":
        m = LogisticModel(len(self.w))
        m.w = self.w.copy()
        m.b = float(self.b)
        return m

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 30, lr: float = 0.1) -> None:
        n = len(y)
        if n == 0:
            return
        for _ in range(epochs):
            p = _sigmoid(X @ self.w + self.b)
            err = p - y
            self.w -= lr * (X.T @ err) / n
            self.b -= lr * float(err.mean())

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return _sigmoid(X @ self.w + self.b)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(np.int64)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float((self.predict(X) == y).mean())

    def auc(self, X: np.ndarray, y: np.ndarray) -> float:
        """ROC-AUC: ranking quality, robust to threshold and class imbalance."""
        scores = self.predict_proba(X)
        pos = scores[y == 1]
        neg = scores[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            return 0.5
        # Mann-Whitney U statistic == AUC, computed via rank sums.
        order = np.argsort(scores, kind="mergesort")
        ranks = np.empty(len(scores), dtype=np.float64)
        ranks[order] = np.arange(1, len(scores) + 1)
        # average ranks for ties
        _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
        cum = np.cumsum(counts)
        start = cum - counts
        avg_rank = (start + cum + 1) / 2.0
        ranks = avg_rank[inv]
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        rank_sum_pos = ranks[y == 1].sum()
        return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    def f1(self, X: np.ndarray, y: np.ndarray) -> float:
        pred = self.predict(X)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        if tp == 0:
            return 0.0
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        return 2 * precision * recall / (precision + recall)


def federated_average(models: list[LogisticModel], sample_counts: list[int]) -> LogisticModel:
    """Combine participant models by sample-weighted averaging (FedAvg)."""
    total = float(sum(sample_counts))
    agg = LogisticModel(len(models[0].w))
    agg.w = np.zeros_like(models[0].w)
    agg.b = 0.0
    for m, n in zip(models, sample_counts):
        weight = n / total
        agg.w += weight * m.w
        agg.b += weight * m.b
    return agg
