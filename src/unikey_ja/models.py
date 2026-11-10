from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class InputMethod(StrEnum):
    QWERTY = "qwerty"
    FAN = "fan"


class Phase(StrEnum):
    HOME = "home"
    REACH = "reach"
    FLICK = "flick"


class MotionPrompt(StrEnum):
    SMALL = "small"
    NATURAL = "natural"
    LARGE = "large"


class Vector3(BaseModel):
    x: float
    y: float
    z: float


class Quaternion(BaseModel):
    w: float
    x: float
    y: float
    z: float


class SensorSample(BaseModel):
    timestamp: float = Field(ge=0)
    user_acceleration: Vector3
    rotation_rate: Vector3
    gravity: Vector3
    attitude: Quaternion
    raw_acceleration: Vector3 | None = None
    phase: Phase | None = None


class GroundTruth(BaseModel):
    sector: str | None = None
    direction: str | None = None
    qwerty_key: str | None = Field(default=None, min_length=1, max_length=16)


class TrialRequest(BaseModel):
    trial_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    input_method: InputMethod
    intended_text: str = Field(min_length=1, max_length=256)
    ground_truth: GroundTruth
    session_id: str = Field(default="default", min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    calibration_condition: MotionPrompt = MotionPrompt.NATURAL
    samples: list[SensorSample] = Field(min_length=4, max_length=2_000)

    @model_validator(mode="after")
    def timestamps_are_strictly_increasing(self) -> TrialRequest:
        timestamps = [sample.timestamp for sample in self.samples]
        if any(b <= a for a, b in zip(timestamps, timestamps[1:], strict=False)):
            raise ValueError("sample timestamps must be strictly increasing")
        if self.input_method == InputMethod.FAN:
            from .geometry import KANA_ROWS
            from .kana import DIRECTIONS

            if self.ground_truth.sector not in KANA_ROWS:
                raise ValueError("fan ground_truth.sector must be one of the ten kana rows")
            if self.ground_truth.direction not in DIRECTIONS:
                raise ValueError("fan ground_truth.direction must be a v0 flick direction")
        elif not self.ground_truth.qwerty_key:
            raise ValueError("qwerty ground_truth.qwerty_key is required")
        return self


class ChoiceResult(BaseModel):
    selected: str
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]


class Prediction(BaseModel):
    status: Literal["predicted", "unavailable", "not_applicable"]
    model: str | None = None
    sector: ChoiceResult | None = None
    direction: ChoiceResult | None = None
    kana: str | None = None
    error: str | None = None


class TrialResponse(BaseModel):
    trial_id: str
    prediction: Prediction
    kana_buffer: str
    converted_text: str
    latency_ms: float
