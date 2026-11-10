from __future__ import annotations

from unikey_ja.geometry import fan_sectors
from unikey_ja.kana import compose_kana
from unikey_ja.models import TrialRequest
from unikey_ja.preprocessing import preprocess, temporal_preprocess

from fixtures import trial_payload


def test_fan_geometry_is_single_ordered_arc() -> None:
    sectors = fan_sectors()
    assert [sector.row for sector in sectors] == list("あかさたなはまやらわ")
    assert [sector.center_degrees for sector in sectors] == [-72, -56, -40, -24, -8, 8, 24, 40, 56, 72]


def test_kana_composition() -> None:
    assert compose_kana("か", "radial_out") == "く"
    assert compose_kana("ら", "clockwise") == "れ"


def test_preprocessing_preserves_two_temporal_phases() -> None:
    trial = TrialRequest.model_validate(trial_payload())
    compact = preprocess(trial.samples)
    assert compact["position_reconstruction"] is False
    assert compact["segmentation"] == "client_labels"
    assert len(compact["trajectory"]["reach"]) == 6
    assert len(compact["trajectory"]["flick"]) == 6
    assert compact["trajectory"]["reach"][0]["attitude_home_relative"] == [1.0, 0.0, 0.0, 0.0]


def test_temporal_preprocessing_retains_128_by_13_sequence() -> None:
    trial = TrialRequest.model_validate(trial_payload())
    temporal = temporal_preprocess(trial.samples)
    assert temporal["schema_version"] == "temporal-v1"
    assert len(temporal["values"]) == 128
    assert len(temporal["values"][0]) == 13
    assert set(temporal["phase_ids"]) == {0, 1}
    assert temporal["position_reconstruction"] is False
    assert temporal["motion_magnitudes"]["peak_user_acceleration"] > 0
