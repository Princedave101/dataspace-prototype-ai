"""
Tamper-evident audit log for the data space.

Every meaningful event in a data space (catalog access, contract negotiation,
a computation run against a sovereign asset) must be logged in a way that lets
any participant or regulator later verify that the record was not altered.

We implement a simple hash-chained ledger: each entry stores the SHA-256 hash
of (previous_hash + canonical_json(entry)). Tampering with any historical entry
breaks the chain, which `verify()` detects. This is the lightweight,
self-contained analogue of the provenance / accountability requirements in
GDPR (Art. 5(2)) and Nigeria's NDPA 2023, and of the traceability that data
space trust frameworks (Gaia-X, IDSA) require.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field, asdict
from typing import Any


GENESIS_HASH = "0" * 64


@dataclass
class AuditEntry:
    seq: int
    timestamp: float
    actor: str            # who initiated the action (a connector id)
    action: str           # e.g. "catalog.request", "contract.negotiate", "compute.run"
    resource: str         # the asset / contract id touched
    decision: str         # "allow" | "deny" | "n/a"
    detail: dict[str, Any]
    prev_hash: str
    entry_hash: str = ""

    def _payload(self) -> str:
        body = {k: v for k, v in asdict(self).items() if k != "entry_hash"}
        return json.dumps(body, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        return hashlib.sha256(self._payload().encode("utf-8")).hexdigest()


class AuditLog:
    """An append-only, hash-chained ledger shared across the data space."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    def record(
        self,
        actor: str,
        action: str,
        resource: str,
        decision: str = "n/a",
        detail: dict[str, Any] | None = None,
    ) -> AuditEntry:
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        entry = AuditEntry(
            seq=len(self._entries),
            timestamp=round(time.time(), 6),
            actor=actor,
            action=action,
            resource=resource,
            decision=decision,
            detail=detail or {},
            prev_hash=prev_hash,
        )
        entry.entry_hash = entry.compute_hash()
        self._entries.append(entry)
        return entry

    def verify(self) -> bool:
        """Return True iff the chain is internally consistent (untampered)."""
        prev = GENESIS_HASH
        for e in self._entries:
            if e.prev_hash != prev:
                return False
            if e.compute_hash() != e.entry_hash:
                return False
            prev = e.entry_hash
        return True

    @property
    def entries(self) -> list[AuditEntry]:
        return list(self._entries)

    def render(self) -> str:
        lines = []
        for e in self._entries:
            lines.append(
                f"  #{e.seq:02d} [{e.decision:>5}] {e.actor:<16} {e.action:<22} "
                f"{e.resource:<22} {e.entry_hash[:10]}…"
            )
        return "\n".join(lines)
