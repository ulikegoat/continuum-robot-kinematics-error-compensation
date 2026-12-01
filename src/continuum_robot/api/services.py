"""Read-only access to validated adapters and saved experiment results."""

from __future__ import annotations

from functools import lru_cache
import math
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd

from continuum_robot.common.paths import FINAL_RESULTS, PHASE3_MODEL
from continuum_robot.gui.model_adapter import (
    EXPERIMENTS, PHYSICAL_MODELS, V2_MODELS, V2_RESULTS, PhysicalAdapter,
    SyntheticAdapter,
)
from continuum_robot.kinematics import pcc_model
from continuum_robot.api.schemas import EvaluateRequest


SYNTHETIC_MODELS = ("PCC", "FFNN")
PROTOCOLS = {
    "random": ("Random interpolation", "Random 70/15/15 split of measured endpoints"),
    "sparse_2": ("Sparse grid - 0.2 mm", "Train on a 0.2 mm actuator grid; test off-grid"),
    "sparse_5": ("Sparse grid - 0.5 mm", "Train on a 0.5 mm actuator grid; test off-grid"),
    "sparse_10": ("Sparse grid - 1.0 mm", "Train on a 1.0 mm actuator grid; test off-grid"),
    "region_1": ("Excluded region - Plane 1", "Test a held-out actuation region in plane 1"),
    "region_2": ("Excluded region - Plane 2", "Test a held-out actuation region in plane 2"),
    "region_3": ("Excluded region - Plane 3", "Test a held-out actuation region in plane 3"),
}
_adapter_lock = RLock()


class ScienceError(Exception):
    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.message = message


def _vector(values: Any) -> tuple[float, float, float]:
    return tuple(float(v) for v in values)  # type: ignore[return-value]


def _curve(values: np.ndarray | None) -> list[tuple[float, float, float]] | None:
    return None if values is None else [_vector(row) for row in values]


def _norm(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def _records(path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [_json_value(row) for row in pd.read_csv(path).to_dict(orient="records")]


@lru_cache(maxsize=1)
def synthetic_adapter() -> SyntheticAdapter:
    with _adapter_lock:
        try:
            return SyntheticAdapter(canonical_reference=True)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise ScienceError(503, "Canonical synthetic reference provenance is unavailable") from exc


@lru_cache(maxsize=7)
def physical_adapter(experiment: str) -> PhysicalAdapter:
    if experiment not in EXPERIMENTS:
        raise ScienceError(404, "Unknown physical experiment")
    with _adapter_lock:
        try:
            return PhysicalAdapter(experiment)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            raise ScienceError(503, "Saved physical artifacts are missing or failed integrity checks") from exc


@lru_cache(maxsize=1)
def experiment_info() -> list[dict[str, Any]]:
    result = []
    for experiment in EXPERIMENTS:
        result_dir = V2_RESULTS / experiment
        model_dir = V2_MODELS / experiment
        required = (result_dir / "metrics.csv", result_dir / "predictions.csv",
                    result_dir / "registration.json", result_dir / "provenance.json",
                    model_dir / "metadata.json", model_dir / "input_scaler.joblib",
                    model_dir / "residual_scaler.joblib")
        available = all(path.is_file() for path in required)
        count = None
        if (result_dir / "metrics.csv").is_file():
            frame = pd.read_csv(result_dir / "metrics.csv", usecols=["method", "N"])
            pcc = frame.loc[frame.method == "PCC", "N"]
            count = int(pcc.iloc[0]) if len(pcc) else None
        models = ["PCC"] + [name for name in PHYSICAL_MODELS if name != "PCC" and
                             (model_dir / ("FFNN.pt" if name == "FFNN" else f"{name}.joblib")).is_file()]
        name, protocol = PROTOCOLS[experiment]
        result.append({"id": experiment, "name": name, "protocol": protocol,
                       "test_count": count, "available": available, "models": models})
    return result


def health() -> dict[str, Any]:
    synthetic_files = (PHASE3_MODEL / "nn_model.pt", PHASE3_MODEL / "x_scaler.pkl",
                       PHASE3_MODEL / "y_scaler.pkl")
    available = sum(item["available"] for item in experiment_info())
    return {"status": "ok", "version": "0.1.0",
            "synthetic_artifacts_available": all(path.is_file() for path in synthetic_files),
            "physical_experiments_available": available}


def config() -> dict[str, Any]:
    return {"tendon_count": 3, "shortening_min_mm": 0.0,
            "shortening_max_mm": 10.0, "max_active_tendons": 2,
            "nominal_length_mm": float(pcc_model.L),
            "tendon_routing_parameter_mm": float(pcc_model.d),
            "modes": ["synthetic", "physical"],
            "synthetic_models": list(SYNTHETIC_MODELS),
            "physical_models": list(PHYSICAL_MODELS),
            "experiments": experiment_info()}


def evaluate(request: EvaluateRequest) -> dict[str, Any]:
    dl = np.asarray(request.tendon_shortening_mm, dtype=float)
    experiment = request.experiment
    if request.mode == "synthetic":
        if experiment is not None:
            raise ScienceError(400, "Synthetic mode does not take a physical experiment")
        if request.observation_index is not None:
            raise ScienceError(400, "Synthetic mode does not take a physical observation")
        if request.model not in SYNTHETIC_MODELS:
            raise ScienceError(400, "Unknown synthetic model")
        scene = synthetic_adapter().evaluate(dl)
        if request.model == "FFNN" and scene["corrected"] is None:
            raise ScienceError(503, "Canonical Phase 3 NN is unavailable")
        source = "Deterministic expectation of the canonical synthetic reference; measurement noise disabled"
        observation = None
    else:
        if experiment is None:
            raise ScienceError(400, "A physical experiment is required")
        if request.model not in PHYSICAL_MODELS:
            raise ScienceError(400, "Unknown physical model")
        adapter = physical_adapter(experiment)
        try:
            scene = adapter.evaluate(dl, request.model)
        except (FileNotFoundError, ValueError, KeyError) as exc:
            raise ScienceError(503, "Selected physical model is missing or failed integrity checks") from exc
        index = request.observation_index
        if index is not None:
            if index < 0 or index >= len(adapter.predictions):
                raise ScienceError(404, "Test observation index is outside the saved split")
            row = adapter.predictions.iloc[index]
            saved_dl = row[["l1", "l2", "l3"]].to_numpy(float) / 10
            if not np.allclose(saved_dl, dl, rtol=0, atol=1e-6):
                raise ScienceError(400, "Observation does not match the requested tendon command")
            scene["reference"] = row[["x_real", "y_real", "z_real"]].to_numpy(float)
        else:
            index = adapter.test_index_for_command(dl)
        observation = None if index is None else {
            "index": index, "row_id": int(adapter.predictions.iloc[index].row_id),
        }
        source = "Phase 6 v2 physical test observations and train-registered analytical PCC"

    pcc = np.asarray(scene["pcc"], dtype=float)
    reference = None if scene["reference"] is None else np.asarray(scene["reference"], dtype=float)
    selected = pcc if request.model == "PCC" else np.asarray(scene["corrected"], dtype=float)
    pcc_error = None if reference is None else _norm(pcc, reference)
    selected_error = None if reference is None or request.model == "PCC" else _norm(selected, reference)
    improvement = None
    if pcc_error is not None and selected_error is not None and pcc_error > 1e-9:
        improvement = 100.0 * (pcc_error - selected_error) / pcc_error
    warnings = []
    if request.mode == "physical":
        warnings.append("Measured endpoints only; the displayed backbone is train-registered analytical PCC")
        warnings.append("Measurement frame and XYZ units are assumed, not independently calibrated")
        if reference is None:
            warnings.append("No measured endpoint for this command in the selected test split")
    else:
        warnings.append("Synthetic reference, not a physical robot measurement")
    if request.model == "PCC":
        warnings.append("Baseline PCC selected; residual compensation inactive")

    return {"mode": request.mode, "experiment": experiment, "model": request.model,
            "tendon_shortening_mm": _vector(dl), "bend_angle_deg": scene["theta_deg"],
            "pcc_curve_mm": _curve(scene["pcc_curve"]),
            "synthetic_reference_curve_mm": _curve(scene["reference_curve"]),
            "pcc_endpoint_mm": _vector(pcc), "selected_endpoint_mm": _vector(selected),
            "reference_endpoint_mm": None if reference is None else _vector(reference),
            "pcc_error_norm_mm": pcc_error, "selected_error_norm_mm": selected_error,
            "improvement_percent": improvement,
            "predicted_residual_mm": None if request.model == "PCC" else _vector(selected - pcc),
            "reference_available": reference is not None,
            "coordinate_frame": scene["frame_label"],
            "reference_label": scene["reference_label"], "source": source,
            "warnings": warnings, "observation": observation}


def metrics(experiment: str) -> dict[str, Any]:
    adapter = physical_adapter(experiment)
    return {"experiment": experiment,
            "rows": [_json_value(row) for row in adapter.metrics.to_dict(orient="records")]}


def workspace(experiment: str, model: str, limit: int) -> dict[str, Any]:
    if model not in PHYSICAL_MODELS:
        raise ScienceError(400, "Unknown physical model")
    adapter = physical_adapter(experiment)
    frame = adapter.predictions
    if f"e_{model}" not in frame.columns:
        raise ScienceError(503, "Saved per-row errors for this model are unavailable")
    indices = np.arange(len(frame)) if limit >= len(frame) else np.linspace(0, len(frame) - 1, limit, dtype=int)
    selected = frame.iloc[indices]
    points = []
    for index, row in zip(indices, selected.itertuples(index=False)):
        active = [f"L{i}" for i, value in enumerate((row.l1, row.l2, row.l3), start=1) if value > 0]
        points.append({"index": int(index), "row_id": int(row.row_id),
                       "position_mm": (float(row.x_real), float(row.y_real), float(row.z_real)),
                       "error_norm_mm": float(getattr(row, f"e_{model}")),
                       "actuation_plane": "+".join(active) if active else "Straight"})
    row = adapter.metrics.loc[adapter.metrics.method == model]
    if row.empty:
        raise ScienceError(503, "Saved aggregate metrics for this model are unavailable")
    return {"experiment": experiment, "model": model, "total_test_count": len(frame),
            "returned_count": len(points), "sample_mode": "full" if len(points) == len(frame) else "light",
            "error_p95_mm": float(row.iloc[0].P95_norm), "error_max_mm": float(row.iloc[0].MAX_norm),
            "points": points}


def sample(experiment: str, index: int) -> dict[str, Any]:
    adapter = physical_adapter(experiment)
    if index < 0 or index >= len(adapter.predictions):
        raise ScienceError(404, "Test observation index is outside the saved split")
    row = adapter.predictions.iloc[index]
    predictions = {}
    for name in PHYSICAL_MODELS:
        if all(f"{axis}_{name}" in row.index for axis in "xyz") and f"e_{name}" in row.index:
            predictions[name] = {"endpoint_mm": tuple(float(row[f"{axis}_{name}"]) for axis in "xyz"),
                                 "error_norm_mm": float(row[f"e_{name}"])}
    return {"experiment": experiment, "index": index, "row_id": int(row.row_id),
            "tendon_shortening_mm": tuple(float(row[f"l{i}"]) / 10 for i in range(1, 4)),
            "measured_endpoint_mm": tuple(float(row[f"{axis}_real"]) for axis in "xyz"),
            "is_outlier": bool(row.is_outlier), "predictions": predictions}


@lru_cache(maxsize=7)
def distribution(experiment: str) -> dict[str, Any]:
    adapter = physical_adapter(experiment)
    errors = {name: adapter.predictions[f"e_{name}"].to_numpy(float)
              for name in PHYSICAL_MODELS if f"e_{name}" in adapter.predictions.columns}
    maximum = max(float(values.max()) for values in errors.values())
    edges = np.linspace(0, maximum * 1.001, 41)
    thresholds = np.linspace(0, maximum * 1.001, 251)
    series = []
    for name, values in errors.items():
        sorted_values = np.sort(values)
        counts, _ = np.histogram(values, bins=edges)
        probabilities = np.searchsorted(sorted_values, thresholds, side="right") / len(values)
        series.append({"model": name, "cdf_error_mm": thresholds.tolist(),
                       "cdf_probability": probabilities.tolist(),
                       "histogram_count": counts.astype(int).tolist()})
    return {"experiment": experiment, "sample_count": len(adapter.predictions),
            "histogram_edges_mm": edges.tolist(), "series": series}


@lru_cache(maxsize=1)
def summary() -> dict[str, Any]:
    v2 = V2_RESULTS
    return {"physical_v2": _records(v2 / "all_metrics.csv"),
            "paired_v1_v2": _records(v2 / "paired_legacy_comparison.csv"),
            "phase3_synthetic": _records(FINAL_RESULTS / "phase3_forward_compensation" / "phase3_metrics.csv"),
            "phase4_deterministic": _records(FINAL_RESULTS / "phase4_ik_validation" / "phase4_ik_metrics.csv"),
            "phase4_noisy": _records(FINAL_RESULTS / "phase4_ik_validation_noise05" / "phase4_ik_metrics.csv"),
            "summer": {name: _records(FINAL_RESULTS / "summer_experiments" / f"{name}_metrics.csv")
                       for name in ("dataset_size", "noise", "generalization", "architecture")}}
