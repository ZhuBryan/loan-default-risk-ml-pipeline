from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import Standardizer, build_feature_frame, engineer_features
from .metrics import PolicyThresholds, make_policy_decisions
from .models import create_model, predict_probabilities


ARTIFACT_VERSION = 1


@dataclass
class LoanDecisionPolicy:
    model_name: str
    model: torch.nn.Module
    feature_names: list[str]
    standardizer: Standardizer
    thresholds: PolicyThresholds
    selection_reason: str

    def _prepare_standardized_features(self, applications_df: pd.DataFrame) -> pd.DataFrame:
        engineered = engineer_features(applications_df)
        feature_frame = build_feature_frame(engineered)
        missing_columns = [column for column in self.feature_names if column not in feature_frame.columns]
        if missing_columns:
            raise ValueError(f"Application frame is missing engineered feature columns: {missing_columns}")
        ordered_features = feature_frame.loc[:, self.feature_names]
        return self.standardizer.transform(ordered_features)

    def predict_probabilities(self, applications_df: pd.DataFrame, batch_size: int = 4096) -> np.ndarray:
        standardized_features = self._prepare_standardized_features(applications_df)
        return predict_probabilities(
            self.model,
            standardized_features.to_numpy(dtype=np.float32),
            batch_size=batch_size,
        )

    def score_applications(self, applications_df: pd.DataFrame, batch_size: int = 4096) -> pd.DataFrame:
        scored_df = applications_df.copy()
        probabilities = self.predict_probabilities(applications_df, batch_size=batch_size)
        scored_df["model_default_probability"] = probabilities
        scored_df["model_decision"] = make_policy_decisions(probabilities, self.thresholds)
        return scored_df

    def metadata(self) -> dict[str, object]:
        return {
            "artifact_version": ARTIFACT_VERSION,
            "model_name": self.model_name,
            "feature_names": self.feature_names,
            "thresholds": self.thresholds.to_dict(),
            "selection_reason": self.selection_reason,
        }

    def to_payload(self) -> dict[str, object]:
        return {
            **self.metadata(),
            "standardizer": self.standardizer.to_dict(),
            "model_state_dict": self.model.state_dict(),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as file_handle:
            torch.save(self.to_payload(), file_handle)

    @classmethod
    def from_payload(cls, payload: dict[str, object]) -> LoanDecisionPolicy:
        if int(payload.get("artifact_version", 0)) != ARTIFACT_VERSION:
            raise ValueError(f"Unsupported artifact version: {payload.get('artifact_version')}")

        feature_names = [str(column) for column in payload["feature_names"]]
        model = create_model(str(payload["model_name"]), len(feature_names))
        model.load_state_dict(payload["model_state_dict"])
        model = model.to("cpu")
        model.eval()

        standardizer_payload = payload["standardizer"]
        thresholds_payload = payload["thresholds"]
        return cls(
            model_name=str(payload["model_name"]),
            model=model,
            feature_names=feature_names,
            standardizer=Standardizer.from_dict(dict(standardizer_payload)),
            thresholds=PolicyThresholds.from_dict(dict(thresholds_payload)),
            selection_reason=str(payload.get("selection_reason", "")),
        )

    @classmethod
    def load(cls, path: Path) -> LoanDecisionPolicy:
        with path.open("rb") as file_handle:
            payload = torch.load(file_handle, map_location="cpu")
        return cls.from_payload(payload)


def load_policy(path: Path) -> LoanDecisionPolicy:
    return LoanDecisionPolicy.load(path)
