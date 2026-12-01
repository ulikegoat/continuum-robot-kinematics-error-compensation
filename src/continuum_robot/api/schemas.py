"""Validated browser-facing contracts. All positions and errors are millimetres."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, field_validator


Vector3 = tuple[float, float, float]
Mode = Literal["synthetic", "physical"]


class EvaluateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Mode
    experiment: str | None = None
    model: str
    tendon_shortening_mm: Vector3
    observation_index: int | None = None

    @field_validator("tendon_shortening_mm", mode="before")
    @classmethod
    def valid_tendons(cls, value: Any) -> Vector3:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("Exactly three tendon shortenings are required")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value):
            raise ValueError("Tendon shortenings must be numeric")
        values = tuple(float(v) for v in value)
        if any(not math.isfinite(v) for v in values):
            raise ValueError("Tendon shortenings must be finite")
        if any(v < 0 or v > 10 for v in values):
            raise ValueError("Each tendon shortening must be between 0 and 10 mm")
        if sum(v > 1e-9 for v in values) > 2:
            raise ValueError("At most two tendons may be active")
        return values  # type: ignore[return-value]


class ObservationRef(BaseModel):
    index: int
    row_id: int


class EvaluationResponse(BaseModel):
    mode: Mode
    experiment: str | None
    model: str
    tendon_shortening_mm: Vector3
    bend_angle_deg: float
    pcc_curve_mm: list[Vector3]
    synthetic_reference_curve_mm: list[Vector3] | None
    pcc_endpoint_mm: Vector3
    selected_endpoint_mm: Vector3
    reference_endpoint_mm: Vector3 | None
    pcc_error_norm_mm: float | None
    selected_error_norm_mm: float | None
    improvement_percent: float | None
    predicted_residual_mm: Vector3 | None
    reference_available: bool
    coordinate_frame: str
    reference_label: str
    source: str
    warnings: list[str]
    observation: ObservationRef | None


class ExperimentInfo(BaseModel):
    id: str
    name: str
    protocol: str
    test_count: int | None
    available: bool
    models: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    synthetic_artifacts_available: bool
    physical_experiments_available: int


class ConfigResponse(BaseModel):
    tendon_count: int
    shortening_min_mm: float
    shortening_max_mm: float
    max_active_tendons: int
    nominal_length_mm: float
    tendon_routing_parameter_mm: float
    modes: list[str]
    synthetic_models: list[str]
    physical_models: list[str]
    experiments: list[ExperimentInfo]


class WorkspacePoint(BaseModel):
    index: int
    row_id: int
    position_mm: Vector3
    error_norm_mm: float
    actuation_plane: str


class WorkspaceResponse(BaseModel):
    experiment: str
    model: str
    total_test_count: int
    returned_count: int
    sample_mode: Literal["light", "full"]
    error_p95_mm: float
    error_max_mm: float
    points: list[WorkspacePoint]


class SavedPrediction(BaseModel):
    endpoint_mm: Vector3
    error_norm_mm: float


class SampleResponse(BaseModel):
    experiment: str
    index: int
    row_id: int
    tendon_shortening_mm: Vector3
    measured_endpoint_mm: Vector3
    is_outlier: bool
    predictions: dict[str, SavedPrediction]


class MetricsResponse(BaseModel):
    experiment: str
    rows: list[dict[str, Any]]


class DistributionSeries(BaseModel):
    model: str
    cdf_error_mm: list[float]
    cdf_probability: list[float]
    histogram_count: list[int]


class DistributionResponse(BaseModel):
    experiment: str
    sample_count: int
    histogram_edges_mm: list[float]
    series: list[DistributionSeries]


class SummaryResponse(BaseModel):
    physical_v2: list[dict[str, Any]]
    paired_v1_v2: list[dict[str, Any]]
    phase3_synthetic: list[dict[str, Any]]
    phase4_deterministic: list[dict[str, Any]]
    phase4_noisy: list[dict[str, Any]]
    summer: dict[str, list[dict[str, Any]]]
