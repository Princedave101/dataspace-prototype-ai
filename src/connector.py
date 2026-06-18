"""
Data space connectors.

A connector is a participant's gateway to the data space. It is the single
point through which every interaction passes, so it is also where policy is
enforced and where audit records are written. This mirrors the role of the
Eclipse Dataspace Components (EDC) connector, which implements the IDSA
Dataspace Protocol (catalog -> contract negotiation -> transfer) on top of the
Gaia-X trust model.

Two roles are modelled:

  ProviderConnector
    Holds a private dataset (never exposed as raw rows over the wire), publishes
    a *catalog* of assets with attached usage policies, negotiates contracts,
    and -- critically -- runs *computations* (local training / gradient steps)
    on behalf of an authorised consumer, returning only model parameters.

  ConsumerConnector
    The AI orchestrator side. Discovers catalogs, negotiates contracts, and
    requests sovereign computations rather than raw data.

The contract negotiation produces an agreement id that subsequent compute calls
must present; the provider re-checks the policy on every call (defence in depth).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .audit import AuditLog
from .policy import AccessRequest, Decision, PolicyEngine, UsagePolicy
from .model import LogisticModel


@dataclass
class Asset:
    asset_id: str
    description: str
    n_samples: int
    n_features: int
    policy: UsagePolicy


@dataclass
class CatalogEntry:
    provider: str
    asset: Asset


@dataclass
class ContractAgreement:
    agreement_id: str
    provider: str
    consumer: str
    asset_id: str
    purpose: str


class ContractError(RuntimeError):
    pass


class ProviderConnector:
    def __init__(self, name: str, X: np.ndarray, y: np.ndarray,
                 policy: UsagePolicy, audit: AuditLog):
        self.name = name
        self._X = X                # PRIVATE: never leaves this object
        self._y = y                # PRIVATE
        self._policy = policy
        self._audit = audit
        self._engine = PolicyEngine()
        self._asset = Asset(
            asset_id=f"asset:{name}:transactions",
            description=f"Labelled transaction records held by {name}",
            n_samples=len(y),
            n_features=X.shape[1],
            policy=policy,
        )
        self._agreements: dict[str, ContractAgreement] = {}

    # --- DSP step 1: catalog -------------------------------------------------
    def catalog(self, requester: str) -> CatalogEntry:
        self._audit.record(requester, "catalog.request", self._asset.asset_id, "allow",
                           {"provider": self.name})
        return CatalogEntry(provider=self.name, asset=self._asset)

    # --- DSP step 2: contract negotiation ------------------------------------
    def negotiate(self, consumer: str, asset_id: str, purpose: str,
                  action: str = "train-local") -> ContractAgreement:
        req = AccessRequest(
            consumer=consumer, asset_id=asset_id, purpose=purpose, action=action,
            context={"local_samples": self._asset.n_samples},
        )
        decision = self._engine.evaluate(self._policy, req)
        self._audit.record(consumer, "contract.negotiate", asset_id,
                           "allow" if decision.allow else "deny",
                           {"purpose": purpose, "action": action, "reason": decision.reason})
        if not decision.allow:
            raise ContractError(decision.reason)
        agreement = ContractAgreement(
            agreement_id=f"agr:{uuid.uuid4().hex[:8]}",
            provider=self.name, consumer=consumer, asset_id=asset_id, purpose=purpose,
        )
        self._agreements[agreement.agreement_id] = agreement
        return agreement

    # --- DSP step 3: sovereign computation (instead of raw transfer) ---------
    def run_local_training(self, agreement_id: str, global_model: LogisticModel,
                           epochs: int, lr: float) -> tuple[LogisticModel, int]:
        """Train the supplied global model on PRIVATE local data; return the
        updated parameters and the local sample count. Raw data never leaves."""
        agreement = self._agreements.get(agreement_id)
        if agreement is None:
            self._audit.record(agreement_id, "compute.run", "unknown", "deny",
                               {"reason": "no such agreement"})
            raise ContractError("invalid or missing contract agreement")

        # Re-enforce policy on every compute call (defence in depth).
        req = AccessRequest(
            consumer=agreement.consumer, asset_id=agreement.asset_id,
            purpose=agreement.purpose, action="train-local",
            context={"local_samples": self._asset.n_samples},
        )
        decision = self._engine.evaluate(self._policy, req)
        if not decision.allow:
            self._audit.record(agreement.consumer, "compute.run", agreement.asset_id,
                               "deny", {"reason": decision.reason})
            raise ContractError(decision.reason)

        local = global_model.copy()
        local.fit(self._X, self._y, epochs=epochs, lr=lr)
        self._audit.record(agreement.consumer, "compute.run", agreement.asset_id, "allow",
                           {"op": "train-local", "n_samples": int(self._asset.n_samples),
                            "returns": "model-parameters-only"})
        return local, int(self._asset.n_samples)

    # An explicit demonstration that raw export is refused by the connector.
    def request_raw(self, consumer: str) -> None:
        req = AccessRequest(consumer, self._asset.asset_id, self._policy.purpose, "export-raw")
        decision = self._engine.evaluate(self._policy, req)
        self._audit.record(consumer, "transfer.raw", self._asset.asset_id,
                           "allow" if decision.allow else "deny", {"reason": decision.reason})
        if not decision.allow:
            raise ContractError(decision.reason)


class ConsumerConnector:
    """The AI orchestrator's connector."""

    def __init__(self, name: str, audit: AuditLog):
        self.name = name
        self._audit = audit

    def discover(self, providers: list[ProviderConnector]) -> list[CatalogEntry]:
        return [p.catalog(self.name) for p in providers]

    def negotiate_all(self, providers: list[ProviderConnector],
                      purpose: str) -> dict[str, ContractAgreement]:
        agreements: dict[str, ContractAgreement] = {}
        for p in providers:
            agr = p.negotiate(self.name, p._asset.asset_id, purpose)
            agreements[p.name] = agr
        return agreements
