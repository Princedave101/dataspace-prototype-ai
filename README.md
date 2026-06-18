# Data Space → AI: a minimal sovereign federated reference

A small, runnable reference implementation that demonstrates **"Data Spaces as
Enablers of AI"** end to end. It models the three core steps of the IDSA
**Dataspace Protocol** (catalog → contract negotiation → transfer), enforces
**ODRL-style usage control**, keeps a **tamper-evident audit ledger**, and then
trains a shared fraud-detection model across three participants by **federated
learning** — so raw data never leaves any node.

## The scenario

Three independent Nigerian payment processors each hold a small, skewed slice of
the fraud landscape. None can train a strong model alone, and none may share raw
customer data (NDPA 2023 / contractual / competitive reasons). The data space
lets them collaborate through connectors:

```
   paystack-msme        flutterwave-sme        kuda-merchant
   (private data)        (private data)        (private data)
        │ connector            │ connector           │ connector
        └──────────┬───────────┴──────────┬──────────┘
                   ▼   model params only   ▼
            sentinel-ai-orchestrator  (FedAvg, never sees raw rows)
```

## What it shows

| Concept (topic #3)              | Where it lives                                |
| ------------------------------- | --------------------------------------------- |
| Catalog / contract / transfer   | `connector.py` (Dataspace-Protocol flow)      |
| Data sovereignty                | raw rows stay inside each `ProviderConnector` |
| Usage control (purpose binding) | `policy.py` — raw export is **refused**       |
| Privacy-preserving AI           | `federated.py` — only parameters move         |
| Trustworthy / auditable AI      | `audit.py` — hash-chained, tamper-evident     |
| The _value_ of pooling data     | federated AUC matches the centralized ceiling |

## clone it

```bash
git clone https://github.com/Princedave101/dataspace-prototype-ai.git
```

## Run it

```bash
uv add -r requirements.txt
uv run main.py
```

### Representative output

```
Best single participant      AUC  0.851
Federated via data space     AUC  0.882   <-- no raw data shared
Centralized (pooled raw)*    AUC  0.882   *reference ceiling, not permitted

AUC lift over best silo: +0.031 | gap to centralized ceiling: +0.000
audit: 52 events, chain integrity verified: True
after tampering with event #03, integrity verified: False (detected)
```

The federated model reaches the accuracy of pooling all the raw data, **without
any raw data ever leaving a participant** — the practical payoff of a data space
for AI.

## Layout

```
dataspace_ai/
  audit.py       hash-chained tamper-evident ledger
  policy.py      ODRL/IDS-style usage-control engine
  model.py       NumPy logistic regression + FedAvg + ROC-AUC
  connector.py   provider/consumer connectors, DSP handshake, sovereign compute
  federated.py   federated training loop + local/centralized baselines
  data.py        small, non-IID synthetic participant datasets
demo.py          end-to-end walkthrough
```

## How this maps to real data spaces

The connector mirrors the **Eclipse Dataspace Components (EDC)** connector, which
implements the IDSA Dataspace Protocol on top of the Gaia-X trust model. In a
production build you would swap: the in-process `Connector` for EDC + an HTTP
data plane; the toy `PolicyEngine` for a real ODRL evaluator; FedAvg-in-memory
for Flower or NVFlare across networked nodes; and the in-memory ledger for an
append-only store. The control flow stays the same.

> Educational reference, not production code. Federated learning alone is not a
> complete privacy guarantee — a hardened build adds secure aggregation and
> differential privacy on the model updates.
