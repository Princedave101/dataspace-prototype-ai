"""
Usage-control policy engine (a minimal ODRL / IDS-style model).

In a real data space the *offer* attached to an asset is an ODRL policy that
travels with the data and is enforced by the connector at the data plane. The
defining feature versus a plain API is that the provider keeps control *after*
access is granted: the consumer is bound to a declared purpose and to a set of
permitted actions, and prohibited actions (e.g. exporting raw rows) are refused
by the provider's own connector rather than trusted to the consumer.

We model the essentials:
  * `purpose`      - what the data may be used for (purpose binding)
  * `permitted`    - actions the provider will perform on the consumer's behalf
  * `prohibited`   - actions the provider will always refuse
  * `constraints`  - extra conditions (e.g. minimum cohort size before any
                     aggregate leaves the node -> a k-anonymity-style guard)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class UsagePolicy:
    purpose: str
    permitted: frozenset[str]
    prohibited: frozenset[str]
    constraints: dict = field(default_factory=dict)

    @staticmethod
    def training_only(min_local_samples: int = 50) -> "UsagePolicy":
        """A typical offer: allow local model training, forbid raw extraction."""
        return UsagePolicy(
            purpose="fraud-model-training",
            permitted=frozenset({"train-local", "compute-gradient"}),
            prohibited=frozenset({"export-raw", "store-raw", "reidentify"}),
            constraints={"min_local_samples": min_local_samples},
        )


@dataclass
class AccessRequest:
    consumer: str
    asset_id: str
    purpose: str
    action: str
    context: dict = field(default_factory=dict)


@dataclass
class Decision:
    allow: bool
    reason: str


class PolicyEngine:
    """Evaluates access requests against the policy attached to an asset."""

    def evaluate(self, policy: UsagePolicy, request: AccessRequest) -> Decision:
        if request.action in policy.prohibited:
            return Decision(False, f"action '{request.action}' is prohibited by the asset policy")
        if request.purpose != policy.purpose:
            return Decision(
                False,
                f"purpose '{request.purpose}' not permitted (offer binds to '{policy.purpose}')",
            )
        if request.action not in policy.permitted:
            return Decision(False, f"action '{request.action}' is not in the permitted set")

        min_n = policy.constraints.get("min_local_samples")
        if min_n is not None:
            local_n = request.context.get("local_samples", 0)
            if local_n < min_n:
                return Decision(
                    False,
                    f"local cohort {local_n} < required minimum {min_n} (anti-reidentification guard)",
                )
        return Decision(True, "request satisfies purpose, permitted action and constraints")
