"""
Federated training orchestration.

The orchestrator never sees raw data. Each round it broadcasts the current
global model to every provider connector, each provider trains locally on its
private data and returns updated parameters, and the orchestrator combines them
with FedAvg. This is the concrete sense in which a data space *enables AI*: the
collaborative model is trainable only because the data space provides governed,
auditable, sovereignty-preserving access to data that would otherwise be siloed.

We report ROC-AUC as the headline metric: it measures ranking quality, is
robust to the class imbalance and threshold sensitivity of fraud detection, and
improves reliably as the effective (pooled) sample size grows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .connector import ConsumerConnector, ContractAgreement, ProviderConnector
from .model import LogisticModel, federated_average


@dataclass
class RoundResult:
    round_index: int
    test_auc: float
    test_accuracy: float


def train_federated(
    orchestrator: ConsumerConnector,
    providers: list[ProviderConnector],
    agreements: dict[str, ContractAgreement],
    X_test: np.ndarray,
    y_test: np.ndarray,
    rounds: int = 15,
    local_epochs: int = 10,
    lr: float = 0.3,
) -> tuple[LogisticModel, list[RoundResult]]:
    n_features = X_test.shape[1]
    global_model = LogisticModel(n_features)
    history: list[RoundResult] = []

    for r in range(rounds):
        local_models: list[LogisticModel] = []
        counts: list[int] = []
        for p in providers:
            agr = agreements[p.name]
            updated, n = p.run_local_training(agr.agreement_id, global_model,
                                              epochs=local_epochs, lr=lr)
            local_models.append(updated)
            counts.append(n)
        global_model = federated_average(local_models, counts)
        history.append(RoundResult(
            round_index=r + 1,
            test_auc=global_model.auc(X_test, y_test),
            test_accuracy=global_model.accuracy(X_test, y_test),
        ))
    return global_model, history


def train_local_only(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
                     epochs: int = 150, lr: float = 0.3) -> tuple[float, float]:
    """Baseline: a single participant training alone on its own siloed data.
    Returns (auc, accuracy)."""
    m = LogisticModel(X.shape[1])
    m.fit(X, y, epochs=epochs, lr=lr)
    return m.auc(X_test, y_test), m.accuracy(X_test, y_test)


def train_centralized(parties, X_test: np.ndarray, y_test: np.ndarray,
                     epochs: int = 150, lr: float = 0.3) -> tuple[float, float]:
    """Hypothetical upper bound: all raw data pooled in one place. NOT achievable
    under sovereignty/privacy constraints -- shown only as a reference ceiling
    for what the federated data space approaches. Returns (auc, accuracy)."""
    Xs = np.vstack([X for _, X, _ in parties])
    ys = np.concatenate([y for _, _, y in parties])
    m = LogisticModel(Xs.shape[1])
    m.fit(Xs, ys, epochs=epochs, lr=lr)
    return m.auc(X_test, y_test), m.accuracy(X_test, y_test)
