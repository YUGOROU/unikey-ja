from __future__ import annotations

import torch

from unikey_ja.temporal_model import TemporalTransformer, stratified_split


def test_temporal_transformer_has_factorized_output_heads() -> None:
    model = TemporalTransformer()
    sector, direction = model(
        torch.zeros(2, 128, 13),
        torch.zeros(2, 128, dtype=torch.long),
    )
    assert sector.shape == (2, 10)
    assert direction.shape == (2, 5)


def test_stratified_split_holds_out_repeated_composed_class() -> None:
    records = [
        {
            "trial_id": f"trial-{index}",
            "ground_truth": {"sector": "か", "direction": "radial_out"},
        }
        for index in range(5)
    ]
    train, validation = stratified_split(records)
    assert len(train) == 4
    assert len(validation) == 1
    assert {record["trial_id"] for record in train}.isdisjoint(
        record["trial_id"] for record in validation
    )
