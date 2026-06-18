"""dataspace_ai: a minimal reference data space that enables privacy-preserving AI."""

from .audit import AuditLog
from .policy import UsagePolicy, PolicyEngine, AccessRequest, Decision
from .model import LogisticModel, federated_average
from .connector import ProviderConnector, ConsumerConnector, ContractError
from .federated import train_federated, train_local_only, train_centralized

__all__ = [
    "AuditLog", "UsagePolicy", "PolicyEngine", "AccessRequest", "Decision",
    "LogisticModel", "federated_average", "ProviderConnector", "ConsumerConnector",
    "ContractError", "train_federated", "train_local_only", "train_centralized",
]
