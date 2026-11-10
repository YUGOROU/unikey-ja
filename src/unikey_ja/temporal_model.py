from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from .geometry import KANA_ROWS
from .kana import DIRECTIONS
from .models import ChoiceResult


SEQUENCE_LENGTH = 128
CHANNEL_COUNT = 13
MODEL_VERSION = "temporal-transformer-v0"


class TemporalTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        width = 64
        self.input_projection = nn.Linear(CHANNEL_COUNT, width)
        self.phase_embedding = nn.Embedding(2, width)
        self.position = nn.Parameter(torch.zeros(1, SEQUENCE_LENGTH, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=4,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.normalization = nn.LayerNorm(width)
        self.sector_head = nn.Linear(width, len(KANA_ROWS))
        self.direction_head = nn.Linear(width, len(DIRECTIONS))
        nn.init.normal_(self.position, std=0.02)

    def forward(self, values: Tensor, phase_ids: Tensor) -> tuple[Tensor, Tensor]:
        encoded = self.input_projection(values) + self.phase_embedding(phase_ids) + self.position
        pooled = self.normalization(self.encoder(encoded).mean(dim=1))
        return self.sector_head(pooled), self.direction_head(pooled)


class TrialDataset(Dataset[tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(
        self,
        records: list[dict[str, Any]],
        mean: Tensor,
        std: Tensor,
        *,
        augment: bool = False,
    ) -> None:
        self.records = records
        self.mean = mean
        self.std = std
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        record = self.records[index]
        temporal = record["temporal_input"]
        values = torch.tensor(temporal["values"], dtype=torch.float32)
        values = (values - self.mean) / self.std
        if self.augment:
            values = values + torch.randn_like(values) * 0.01
        phase_ids = torch.tensor(temporal["phase_ids"], dtype=torch.long)
        truth = record["ground_truth"]
        return (
            values,
            phase_ids,
            torch.tensor(KANA_ROWS.index(truth["sector"]), dtype=torch.long),
            torch.tensor(DIRECTIONS.index(truth["direction"]), dtype=torch.long),
        )


def eligible_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record
        for record in records
        if record.get("input_method") == "fan"
        and record.get("temporal_input", {}).get("schema_version") == "temporal-v1"
        and record.get("ground_truth", {}).get("sector") in KANA_ROWS
        and record.get("ground_truth", {}).get("direction") in DIRECTIONS
    ]


def stratified_split(
    records: list[dict[str, Any]], holdout_fraction: float = 0.2
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        truth = record["ground_truth"]
        groups[(truth["sector"], truth["direction"])].append(record)
    train: list[dict[str, Any]] = []
    validation: list[dict[str, Any]] = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda item: item["trial_id"])
        if len(group) < 2:
            train.extend(group)
            continue
        count = max(1, round(len(group) * holdout_fraction))
        validation.extend(group[-count:])
        train.extend(group[:-count])
    return train, validation


def normalization(records: list[dict[str, Any]]) -> tuple[Tensor, Tensor]:
    values = torch.tensor(
        [record["temporal_input"]["values"] for record in records], dtype=torch.float32
    )
    mean = values.mean(dim=(0, 1))
    std = values.std(dim=(0, 1)).clamp_min(1e-5)
    return mean, std


def _device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@dataclass
class TrainingResult:
    checkpoint: str
    train_count: int
    validation_count: int
    best_epoch: int
    validation_loss: float
    device: str


def train_transformer(records: list[dict[str, Any]], checkpoint: Path) -> TrainingResult:
    torch.manual_seed(7)
    random.seed(7)
    usable = eligible_records(records)
    train_records, validation_records = stratified_split(usable)
    if not validation_records:
        raise ValueError("at least two trials in one composed class are required for held-out training")
    mean, std = normalization(train_records)
    train_loader = DataLoader(
        TrialDataset(train_records, mean, std, augment=True), batch_size=32, shuffle=True
    )
    validation_loader = DataLoader(
        TrialDataset(validation_records, mean, std), batch_size=32, shuffle=False
    )
    device = _device()
    model = TemporalTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    loss_function = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_epoch = 0
    patience = 0
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, 81):
        model.train()
        for values, phases, sectors, directions in train_loader:
            values, phases = values.to(device), phases.to(device)
            sectors, directions = sectors.to(device), directions.to(device)
            optimizer.zero_grad(set_to_none=True)
            sector_logits, direction_logits = model(values, phases)
            loss = loss_function(sector_logits, sectors) + loss_function(
                direction_logits, directions
            )
            loss.backward()
            optimizer.step()
        model.eval()
        total = 0.0
        batches = 0
        with torch.no_grad():
            for values, phases, sectors, directions in validation_loader:
                sector_logits, direction_logits = model(values.to(device), phases.to(device))
                loss = loss_function(sector_logits, sectors.to(device)) + loss_function(
                    direction_logits, directions.to(device)
                )
                total += float(loss.item())
                batches += 1
        validation_loss = total / batches
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            patience = 0
            torch.save(
                {
                    "model_version": MODEL_VERSION,
                    "state_dict": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "train_trial_ids": [record["trial_id"] for record in train_records],
                    "validation_trial_ids": [record["trial_id"] for record in validation_records],
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                },
                checkpoint,
            )
        else:
            patience += 1
            if patience >= 10:
                break
    return TrainingResult(
        checkpoint=str(checkpoint),
        train_count=len(train_records),
        validation_count=len(validation_records),
        best_epoch=best_epoch,
        validation_loss=round(best_loss, 6),
        device=str(device),
    )


class TransformerClassifier:
    def __init__(self, checkpoint: Path) -> None:
        self.checkpoint = checkpoint

    @property
    def available(self) -> bool:
        return self.checkpoint.is_file()

    def classify_temporal(
        self, temporal: dict[str, object]
    ) -> tuple[str, ChoiceResult, ChoiceResult]:
        payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model = TemporalTransformer()
        model.load_state_dict(payload["state_dict"])
        model.eval()
        values = torch.tensor(temporal["values"], dtype=torch.float32)
        values = ((values - payload["mean"]) / payload["std"]).unsqueeze(0)
        phases = torch.tensor(temporal["phase_ids"], dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            sector_logits, direction_logits = model(values, phases)
        sector_probabilities = torch.softmax(sector_logits[0], dim=0).tolist()
        direction_probabilities = torch.softmax(direction_logits[0], dim=0).tolist()
        sector_index = int(torch.argmax(sector_logits[0]))
        direction_index = int(torch.argmax(direction_logits[0]))
        sector = ChoiceResult(
            selected=KANA_ROWS[sector_index],
            confidence=sector_probabilities[sector_index],
            probabilities=dict(zip(KANA_ROWS, sector_probabilities, strict=True)),
        )
        direction = ChoiceResult(
            selected=DIRECTIONS[direction_index],
            confidence=direction_probabilities[direction_index],
            probabilities=dict(zip(DIRECTIONS, direction_probabilities, strict=True)),
        )
        return payload["model_version"], sector, direction


def checkpoint_metadata(checkpoint: Path) -> dict[str, Any] | None:
    if not checkpoint.is_file():
        return None
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return {
        "model_version": payload["model_version"],
        "epoch": payload["epoch"],
        "validation_loss": payload["validation_loss"],
        "train_count": len(payload["train_trial_ids"]),
        "validation_count": len(payload["validation_trial_ids"]),
    }
