# Federated learning and privacy demo

## Standard Flower FedAvg
Install `pip install -r requirements-fl.txt`, prepare each participant's local CSV (8 numeric feature columns plus a label column), run `python server.py`, then run `python client.py --server 127.0.0.1:8080 --data client_a.csv` on each client. The existing Flower example performs FedAvg parameter aggregation.

## Secure aggregation + DP prototype
`privacy.py` provides:
- L2 clipping of each client update.
- Pairwise pseudorandom masks. Each pair adds opposite masks to their respective updates; the masks cancel when the server sums masked updates.
- Gaussian noise added to the aggregate before averaging.

The API demonstration is `POST /api/federated/secure-dp-demo` and requires user login plus FL consent. It runs a deterministic synthetic three-client round and returns the aggregate and a clearly labelled illustrative privacy bound.

**Important:** the privacy module is an educational prototype, not a production SecAgg+ implementation. It assumes pairwise secrets have been distributed securely out-of-band; it does not implement authenticated key exchange, secret sharing, client dropout recovery, malicious-client defence, TLS, a formal privacy accountant, or repeated-release composition. The demo's epsilon expression is a basic Gaussian-mechanism bound for one release under stated clipping assumptions, not an end-to-end system guarantee. Do not use this code for sensitive real-world model training without replacing it with a reviewed secure aggregation protocol and a formal accountant.

## Text ambiguity FedAvg training (separate from inference)

From `backend\federated`, run:

```powershell
python train_ambiguity.py --data ambiguity_training.csv --clients 3 --rounds 5 --checkpoint federated_ambiguity.pt
```

`training.py` validates labeled sentence data, creates a stratified train/validation split, partitions local training rows among at least three simulated clients, trains a common PyTorch text classifier locally, and aggregates model state by each client's number of training samples. The aggregate is returned to each client on the next round. The checkpoint stores the global model and per-round training loss and validation loss/accuracy/precision/recall/F1. `load_checkpoint(path)` loads it for further evaluation or local use.

The bundled CSV is a small, manually curated development fixture, not a broad or representative benchmark. Its labels can be subjective, its examples are limited, and passing these examples does not establish generalization. Replace or augment it with a reviewed, appropriately licensed labeled corpus. The `/api/meaning-radar/corrections/export` endpoint exports only examples explicitly saved with user consent as JSONL; review exports for residual personal details and combine positive corrections with clear/negative examples before training. Corrections do not trigger automatic training.

This is a local simulation: clients are Python objects in one process, not independent production devices or organizations. The code does not provide secure aggregation, transport security, client authentication, differential privacy, or protection against a malicious coordinator. No raw sentence transfer is part of the simulated aggregation; client model updates are shared.
