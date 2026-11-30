"""PyTorch neural-network baseline for terminal loan default prediction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data_pipeline import chronological_split, load_terminal_loans, make_preprocessor, split_features


ROOT = Path(__file__).resolve().parents[1]


class CreditRiskNet(nn.Module):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)


def train_pytorch(max_rows: int = 300_000, epochs: int = 12) -> dict:
    frame = load_terminal_loans(max_rows=max_rows)
    split = chronological_split(frame)
    x_train, y_train, x_validation, y_validation, x_test, y_test = split_features(split)
    preprocessor = make_preprocessor(frame)
    x_train_array = preprocessor.fit_transform(x_train).astype(np.float32)
    x_validation_array = preprocessor.transform(x_validation).astype(np.float32)
    x_test_array = preprocessor.transform(x_test).astype(np.float32)
    if hasattr(x_train_array, "toarray"):
        x_train_array = x_train_array.toarray()
        x_validation_array = x_validation_array.toarray()
        x_test_array = x_test_array.toarray()

    positive_weight = torch.tensor(
        [(1 - y_train.mean()) / y_train.mean()], dtype=torch.float32
    )
    train_dataset = TensorDataset(
        torch.from_numpy(x_train_array),
        torch.from_numpy(y_train.to_numpy(dtype=np.float32)),
    )
    validation_features = torch.from_numpy(x_validation_array)
    validation_target = torch.from_numpy(y_validation.to_numpy(dtype=np.float32))

    model = CreditRiskNet(x_train_array.shape[1])
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    loader = DataLoader(train_dataset, batch_size=2048, shuffle=True)

    train_losses = []
    validation_losses = []
    best_state = copy.deepcopy(model.state_dict())
    best_validation_loss = float("inf")
    patience = 3
    stale_epochs = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for features, target in loader:
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(features)
        train_loss = epoch_loss / len(train_dataset)

        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_features)
            validation_loss = criterion(validation_logits, validation_target).item()
        train_losses.append(train_loss)
        validation_losses.append(validation_loss)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break
        print(f"epoch={epoch + 1} train_loss={train_loss:.5f} validation_loss={validation_loss:.5f}")

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probability = torch.sigmoid(model(torch.from_numpy(x_test_array))).numpy()
    test_prediction = (test_probability >= 0.5).astype(int)
    test_target = y_test.to_numpy()
    metrics = {
        "accuracy": float(accuracy_score(test_target, test_prediction)),
        "f1": float(f1_score(test_target, test_prediction, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_target, test_probability)),
        "pr_auc": float(average_precision_score(test_target, test_probability)),
    }

    output = ROOT / "models"
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": best_state, "input_size": x_train_array.shape[1]}, output / "pytorch_credit_model.pt")
    (output / "pytorch_results.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label="Training")
    ax.plot(validation_losses, label="Validation")
    ax.set(title="PyTorch Learning Curves", xlabel="Epoch", ylabel="Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "pytorch_learning_curves.png", dpi=150)
    plt.close(fig)
    print(json.dumps(metrics, sort_keys=True))
    return metrics


if __name__ == "__main__":
    train_pytorch()
