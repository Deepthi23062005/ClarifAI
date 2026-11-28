"""Simulated text FedAvg training; raw example text stays inside each local client."""
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


FEATURES = 256


class TextAmbiguityModel(nn.Module):
    def __init__(self, feature_count=FEATURES):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(feature_count, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, features):
        return self.layers(features)


def _vectorize(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    features = torch.zeros(FEATURES, dtype=torch.float32)
    units = tokens + ["_".join(pair) for pair in zip(tokens, tokens[1:])]
    for unit in units:
        index = int.from_bytes(
            hashlib.blake2b(unit.encode("utf-8"), digest_size=4).digest(), "big"
        ) % FEATURES
        features[index] += 1
    norm = torch.linalg.vector_norm(features)
    return features / norm if norm > 0 else features


def load_labeled_dataset(path):
    path = Path(path)
    records = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        if path.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at line {line_number}") from exc
                records.append(row)
        else:
            records.extend(csv.DictReader(source))

    validated = []
    for index, row in enumerate(records, 1):
        text = str(row.get("sentence", "")).strip()
        try:
            label = int(row.get("label"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Example {index} has a missing or invalid label") from exc
        if not text or len(text) > 10000:
            raise ValueError(f"Example {index} has an empty or overlong sentence")
        if label not in (0, 1):
            raise ValueError(f"Example {index} label must be 0 (clear) or 1 (ambiguous)")
        validated.append((text, label))
    if len(validated) < 12:
        raise ValueError("At least 12 labeled examples are required")
    if {label for _, label in validated} != {0, 1}:
        raise ValueError("The dataset must contain both clear and ambiguous labels")
    return validated


def _split_by_label(records, validation_fraction, seed):
    if not 0.05 <= validation_fraction <= 0.4:
        raise ValueError("validation_fraction must be between 0.05 and 0.4")
    rng = random.Random(seed)
    train, validation = [], []
    for label in (0, 1):
        class_records = [row for row in records if row[1] == label]
        if len(class_records) < 4:
            raise ValueError("Each label needs at least four examples for splitting")
        rng.shuffle(class_records)
        validation_count = max(1, round(len(class_records) * validation_fraction))
        validation.extend(class_records[:validation_count])
        train.extend(class_records[validation_count:])
    rng.shuffle(train)
    rng.shuffle(validation)
    return train, validation


def _partition_clients(records, num_clients):
    if num_clients < 3:
        raise ValueError("At least three simulated clients are required")
    clients = [[] for _ in range(num_clients)]
    for label in (0, 1):
        class_records = [row for row in records if row[1] == label]
        if len(class_records) < num_clients:
            raise ValueError("Training split must provide each client both labels")
        for index, record in enumerate(class_records):
            clients[index % num_clients].append(record)
    return clients


def _tensors(records):
    x = torch.stack([_vectorize(text) for text, _ in records])
    y = torch.tensor([label for _, label in records], dtype=torch.long)
    return x, y


def _train_client(global_state, records, epochs, seed):
    torch.manual_seed(seed)
    model = TextAmbiguityModel()
    model.load_state_dict(global_state)
    features, labels = _tensors(records)
    loader = DataLoader(TensorDataset(features, labels), batch_size=8, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    losses = []
    for _ in range(epochs):
        for batch_features, batch_labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_features), batch_labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
    return model.state_dict(), len(records), sum(losses) / len(losses)


def _evaluate(model, records):
    features, labels = _tensors(records)
    model.eval()
    with torch.no_grad():
        logits = model(features)
        loss = float(nn.CrossEntropyLoss()(logits, labels))
        predicted = logits.argmax(dim=1)
        accuracy = float((predicted == labels).float().mean())
        true_positive = int(((predicted == 1) & (labels == 1)).sum())
        false_positive = int(((predicted == 1) & (labels == 0)).sum())
        false_negative = int(((predicted == 0) & (labels == 1)).sum())
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {"loss": loss, "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1}


def train_federated(
    dataset_path,
    num_clients=3,
    rounds=5,
    local_epochs=1,
    validation_fraction=0.2,
    seed=17,
    checkpoint_path="federated_ambiguity.pt",
):
    if rounds < 1 or local_epochs < 1:
        raise ValueError("rounds and local_epochs must be positive")
    torch.manual_seed(seed)
    records = load_labeled_dataset(dataset_path)
    training, validation = _split_by_label(records, validation_fraction, seed)
    client_records = _partition_clients(training, num_clients)
    model = TextAmbiguityModel()
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = []

    for round_number in range(1, rounds + 1):
        updates = [
            _train_client(state, local_data, local_epochs, seed + round_number * 100 + client_id)
            for client_id, local_data in enumerate(client_records)
        ]
        total_samples = sum(sample_count for _, sample_count, _ in updates)
        aggregated = {}
        for key in state:
            aggregated[key] = sum(
                client_state[key] * sample_count
                for client_state, sample_count, _ in updates
            ) / total_samples
        state = aggregated
        model.load_state_dict(state)
        metrics = _evaluate(model, validation)
        history.append({
            "round": round_number,
            "training_loss": sum(loss * count for _, count, loss in updates) / total_samples,
            "validation": metrics,
            "client_sample_counts": [count for _, count, _ in updates],
        })

    checkpoint = {
        "format_version": 1,
        "feature_count": FEATURES,
        "model_state": model.state_dict(),
        "rounds": rounds,
        "validation_metrics": history[-1]["validation"],
        "history": history,
        "dataset_count": len(records),
        "training_notice": (
            "Simulated clients and a small labeled dataset are not production federated "
            "deployment or evidence of generalization to all sentences."
        ),
    }
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, checkpoint_path)
    return checkpoint


def load_checkpoint(path, model=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1 or checkpoint.get("feature_count") != FEATURES:
        raise ValueError("Unsupported ambiguity checkpoint format")
    model = model or TextAmbiguityModel()
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model, checkpoint
