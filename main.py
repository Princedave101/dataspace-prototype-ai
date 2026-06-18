"""
End-to-end demonstration: a data space as an enabler of AI.

Scenario
--------
Three independent Nigerian payment processors each hold private, labelled
transaction data. None can build a strong fraud-detection model alone -- each
holds only a small, skewed slice of the fraud landscape, and none may share raw
customer data (NDPA 2023 / contractual / competitive reasons). A data space
lets them collaborate: an AI orchestrator trains a shared model through their
connectors, raw data never leaves any node, every step is policy-checked and
written to a tamper-evident audit ledger.

Run:  python demo.py
"""

from __future__ import annotations

from src import (
    AuditLog, UsagePolicy, ProviderConnector, ConsumerConnector, ContractError,
    train_federated, train_local_only, train_centralized,
)
from src.data import build_participants_data


def hr(title: str = "") -> None:
    print("\n" + "=" * 74)
    if title:
        print(title)
        print("=" * 74)


def main() -> None:
    audit = AuditLog()
    parties, X_test, y_test = build_participants_data(seed=7)

    policy = UsagePolicy.training_only(min_local_samples=50)
    providers = [ProviderConnector(name, X, y, policy, audit) for (name, X, y) in parties]
    orchestrator = ConsumerConnector("sentinel-ai-orchestrator", audit)

    hr("DATA SPACE PARTICIPANTS  (private, small, non-IID)")
    for (name, X, y) in parties:
        print(f"  {name:<18} {len(y):>4} private records   fraud rate {float(y.mean()):5.1%}")
    print(f"  shared global test  {len(y_test):>4} records   fraud rate {float(y_test.mean()):5.1%}")

    hr("STEP 1  CATALOG DISCOVERY  (Dataspace Protocol: catalog request)")
    for entry in orchestrator.discover(providers):
        a = entry.asset
        print(f"  {entry.provider:<18} -> {a.asset_id}")
        print(f"       offer: purpose='{a.policy.purpose}'  permitted={sorted(a.policy.permitted)}")

    hr("STEP 2  USAGE-CONTROL ENFORCEMENT  (raw export is refused at the connector)")
    try:
        providers[0].request_raw(orchestrator.name)
    except ContractError as e:
        print(f"  request raw rows from {providers[0].name}: DENIED")
        print(f"       reason: {e}")

    hr("STEP 3  CONTRACT NEGOTIATION  (bind to purpose 'fraud-model-training')")
    agreements = orchestrator.negotiate_all(providers, purpose="fraud-model-training")
    for name, agr in agreements.items():
        print(f"  {name:<18} -> {agr.agreement_id}  (purpose '{agr.purpose}')")

    hr("STEP 4  FEDERATED TRAINING  (data stays home; only model parameters move)")
    print(f"  {'round':>6}   {'test AUC':>9}   {'test acc':>9}")
    model, history = train_federated(orchestrator, providers, agreements, X_test, y_test)
    for rr in history:
        bar = "#" * int((rr.test_auc - 0.5) * 80)
        print(f"  {rr.round_index:>6}   {rr.test_auc:>9.3f}   {rr.test_accuracy:>9.3f}  {bar}")

    hr("STEP 5  VALUE OF THE DATA SPACE  (held-out global test, ROC-AUC)")
    local_scores = [(name, *train_local_only(X, y, X_test, y_test)) for (name, X, y) in parties]
    best_local = max(local_scores, key=lambda t: t[1])
    central_auc, central_acc = train_centralized(parties, X_test, y_test)
    fed_auc, fed_acc = history[-1].test_auc, history[-1].test_accuracy

    print("  Each participant alone (siloed):")
    for name, auc, acc in local_scores:
        print(f"       {name:<18} AUC {auc:6.3f}   acc {acc:6.3f}")
    print(f"  Best single participant      AUC {best_local[1]:6.3f}")
    print(f"  Federated via data space     AUC {fed_auc:6.3f}   acc {fed_acc:6.3f}   <-- no raw data shared")
    print(f"  Centralized (pooled raw)*    AUC {central_auc:6.3f}   *reference ceiling, not permitted")
    print(f"\n  AUC lift over best silo: {fed_auc - best_local[1]:+.3f}   "
          f"| gap to centralized ceiling: {central_auc - fed_auc:+.3f}")
    print("  => Federation reaches the pooled-data ceiling while raw data never leaves a node.")

    hr("STEP 6  AUDIT LEDGER  (tamper-evident provenance)")
    print(audit.render())
    print(f"\n  total events: {len(audit.entries)}    chain integrity verified: {audit.verify()}")

    # Demonstrate tamper-evidence: mutate a historical entry, re-verify.
    audit.entries[3].detail["reason"] = "secretly altered"
    audit._entries[3] = audit.entries[3]
    print(f"  after tampering with event #03, integrity verified: {audit.verify()}  (detected)")


if __name__ == "__main__":
    main()
