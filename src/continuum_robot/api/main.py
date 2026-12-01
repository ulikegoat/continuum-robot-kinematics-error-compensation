"""Localhost API serving existing synthetic and physical validation artifacts."""

from __future__ import annotations

from typing import Callable, TypeVar

from fastapi import FastAPI, HTTPException, Query

from continuum_robot.api import services
from continuum_robot.api.schemas import (
    ConfigResponse, DistributionResponse, EvaluateRequest, EvaluationResponse, ExperimentInfo,
    HealthResponse, MetricsResponse, SampleResponse, SummaryResponse,
    WorkspaceResponse,
)


app = FastAPI(title="Continuum Lab API", version="0.1.0")
T = TypeVar("T")


def _serve(function: Callable[..., T], *args: object) -> T:
    try:
        return function(*args)
    except services.ScienceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse.model_validate(services.health())


@app.get("/api/config", response_model=ConfigResponse)
def config() -> ConfigResponse:
    return ConfigResponse.model_validate(services.config())


@app.get("/api/experiments", response_model=list[ExperimentInfo])
def experiments() -> list[ExperimentInfo]:
    return [ExperimentInfo.model_validate(item) for item in services.experiment_info()]


@app.post("/api/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluateRequest) -> EvaluationResponse:
    return EvaluationResponse.model_validate(_serve(services.evaluate, request))


@app.get("/api/experiments/{experiment}/metrics", response_model=MetricsResponse)
def metrics(experiment: str) -> MetricsResponse:
    return MetricsResponse.model_validate(_serve(services.metrics, experiment))


@app.get("/api/experiments/{experiment}/workspace", response_model=WorkspaceResponse)
def workspace(experiment: str, model: str = "PCC",
              limit: int = Query(default=750, ge=1, le=30000)) -> WorkspaceResponse:
    return WorkspaceResponse.model_validate(_serve(services.workspace, experiment, model, limit))


@app.get("/api/experiments/{experiment}/distribution", response_model=DistributionResponse)
def distribution(experiment: str) -> DistributionResponse:
    return DistributionResponse.model_validate(_serve(services.distribution, experiment))


@app.get("/api/experiments/{experiment}/samples/{index}", response_model=SampleResponse)
def sample(experiment: str, index: int) -> SampleResponse:
    return SampleResponse.model_validate(_serve(services.sample, experiment, index))


@app.get("/api/results/summary", response_model=SummaryResponse)
def summary() -> SummaryResponse:
    return SummaryResponse.model_validate(services.summary())
