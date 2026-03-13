from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .metrics import roc_auc_score


class LogisticRiskModel(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(1)


class MLPRiskModel(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(1)


MODEL_REGISTRY: dict[str, type[nn.Module]] = {
    "Logistic regression": LogisticRiskModel,
    "MLP challenger": MLPRiskModel,
}


def create_model(model_name: str, input_dim: int) -> nn.Module:
    try:
        model_class = MODEL_REGISTRY[model_name]
    except KeyError as exc:
        available_models = ", ".join(sorted(MODEL_REGISTRY))
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available_models}") from exc
    return model_class(input_dim)


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    patience: int
    pos_weight: float
    seed: int
    batch_size: int = 256


@dataclass
class TrainingRun:
    model: nn.Module
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_auc: float


def _model_device(model: nn.Module) -> torch.device:
    first_parameter = next(model.parameters(), None)
    return first_parameter.device if first_parameter is not None else torch.device("cpu")


def train_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainingConfig,
) -> TrainingRun:
    torch.manual_seed(config.seed)
    device = torch.device("cpu")
    model = model.to(device)

    train_features = torch.as_tensor(X_train, dtype=torch.float32)
    train_labels = torch.as_tensor(y_train, dtype=torch.float32)
    validation_features = torch.as_tensor(X_val, dtype=torch.float32, device=device)
    validation_labels = torch.as_tensor(y_val, dtype=torch.float32, device=device)

    train_dataset = TensorDataset(train_features, train_labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=min(config.batch_size, max(len(train_dataset), 1)),
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([config.pos_weight], dtype=torch.float32, device=device))

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_validation_auc = -np.inf
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        seen_examples = 0

        for batch_features, batch_labels in train_loader:
            batch_features = batch_features.to(device)
            batch_labels = batch_labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            train_logits = model(batch_features)
            train_loss = loss_fn(train_logits, batch_labels)
            train_loss.backward()
            optimizer.step()

            batch_size = batch_features.shape[0]
            running_loss += float(train_loss.item()) * batch_size
            seen_examples += batch_size

        average_train_loss = running_loss / max(seen_examples, 1)

        model.eval()
        with torch.no_grad():
            validation_logits = model(validation_features)
            validation_loss = float(loss_fn(validation_logits, validation_labels).item())
            validation_probabilities = torch.sigmoid(validation_logits).cpu().numpy()

        validation_auc = roc_auc_score(y_val, validation_probabilities)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": average_train_loss,
                "val_loss": validation_loss,
                "val_auc": float(validation_auc),
            }
        )

        if validation_auc > best_validation_auc + 1e-4:
            best_state = deepcopy(model.state_dict())
            best_epoch = epoch
            best_validation_auc = float(validation_auc)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= config.patience:
            break

    model.load_state_dict(best_state)
    model = model.to("cpu")
    return TrainingRun(
        model=model,
        history=history,
        best_epoch=best_epoch,
        best_validation_auc=best_validation_auc,
    )


def predict_probabilities(model: nn.Module, features: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    feature_array = np.asarray(features, dtype=np.float32)
    if feature_array.ndim != 2:
        raise ValueError("features must be a 2D array.")
    if feature_array.shape[0] == 0:
        return np.empty(0, dtype=float)

    device = _model_device(model)
    outputs: list[np.ndarray] = []

    model.eval()
    with torch.no_grad():
        for start in range(0, feature_array.shape[0], batch_size):
            stop = min(start + batch_size, feature_array.shape[0])
            batch = torch.as_tensor(feature_array[start:stop], dtype=torch.float32, device=device)
            outputs.append(torch.sigmoid(model(batch)).cpu().numpy())

    return np.concatenate(outputs, axis=0)


def local_feature_attributions(
    model: nn.Module,
    standardized_row: pd.Series,
    raw_row: pd.Series,
    feature_labels: dict[str, str],
) -> pd.DataFrame:
    device = _model_device(model)
    standardized_values = standardized_row.to_numpy(dtype=np.float32, copy=True)

    # Gradient x input is a lightweight attribution that works for both linear and nonlinear models.
    feature_tensor = torch.as_tensor(standardized_values.reshape(1, -1), dtype=torch.float32, device=device)
    feature_tensor.requires_grad_(True)

    model.eval()
    model.zero_grad(set_to_none=True)
    logit = model(feature_tensor).squeeze()
    logit.backward()

    gradients = feature_tensor.grad.detach().cpu().numpy().reshape(-1)
    contributions = gradients * standardized_values

    explanation_frame = pd.DataFrame(
        {
            "feature": standardized_row.index.tolist(),
            "feature_label": [feature_labels.get(column, column) for column in standardized_row.index],
            "value": raw_row.loc[standardized_row.index].to_numpy(),
            "local_weight": gradients,
            "contribution": contributions,
        }
    )
    explanation_frame["absolute_contribution"] = explanation_frame["contribution"].abs()
    return explanation_frame.sort_values("absolute_contribution", ascending=False)
