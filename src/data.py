"""
Synthetic data generation for the demo.

Three participants (think: independent Nigerian fintechs / MSME payment
processors) each hold a SMALL, mildly skewed slice of the overall fraud
landscape. No single party has enough data to train a robust model, and each
party's label balance is skewed differently (non-IID). The win from the data
space comes from pooling the *effective sample size* across parties: federated
learning lets them reach a model trained on ~3x the data without any raw rows
ever leaving a node. The held-out test set is drawn from the global population,
so it rewards generalisation rather than overfitting one small silo.
"""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

N_FEATURES = 8
PARTY_NAMES = ["paystack-msme", "flutterwave-sme", "kuda-merchant"]


def _make_pool(n_samples: int, seed: int):
    X, y = make_classification(
        n_samples=n_samples,
        n_features=N_FEATURES,
        n_informative=6,
        n_redundant=0,
        n_clusters_per_class=1,
        weights=[0.80, 0.20],      # imbalanced, like real fraud
        flip_y=0.02,
        class_sep=1.05,
        random_state=seed,
    )
    # Standardise features (make_classification is roughly centred already; this
    # stabilises gradient descent across the small, skewed party shards).
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    return X.astype(np.float64), y.astype(np.int64)


def build_participants_data(seed: int = 7, per_party: int = 60):
    """
    Returns:
      parties: list of (name, X_local, y_local) -- private to each participant
      X_test, y_test: a large, representative, held-out global evaluation set
    """
    rng = np.random.default_rng(seed)
    X, y = _make_pool(n_samples=5000, seed=seed)

    X_tr, X_test, y_tr, y_test = train_test_split(
        X, y, test_size=0.5, random_state=seed, stratify=y
    )

    pos = np.where(y_tr == 1)[0]
    neg = np.where(y_tr == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    # Each party gets a small shard with a DIFFERENT fraud ratio (non-IID label skew).
    fraud_ratios = [0.30, 0.18, 0.10]
    parties = []
    p_cursor = n_cursor = 0
    for name, ratio in zip(PARTY_NAMES, fraud_ratios):
        n_pos = int(round(per_party * ratio))
        n_neg = per_party - n_pos
        idx = np.concatenate([pos[p_cursor:p_cursor + n_pos],
                              neg[n_cursor:n_cursor + n_neg]])
        p_cursor += n_pos
        n_cursor += n_neg
        rng.shuffle(idx)
        parties.append((name, X_tr[idx], y_tr[idx]))
    return parties, X_test, y_test
