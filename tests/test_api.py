"""Read-only API contract and saved-artifact parity checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from continuum_robot.api.main import app
from continuum_robot.api import services


client = TestClient(app)


def test_health_and_config_are_read_only_descriptors():
    health = client.get("/api/health")
    assert health.status_code == 200
    config = client.get("/api/config")
    assert config.status_code == 200
    body = config.json()
    assert body["tendon_count"] == 3
    assert body["shortening_max_mm"] == 10
    assert body["max_active_tendons"] == 2
    assert len(body["experiments"]) == 7


@pytest.mark.parametrize("command", [[11, 0, 0], [-1, 0, 0], [1, 1, 1], [1, 2]])
def test_invalid_commands_rejected(command):
    response = client.post("/api/evaluate", json={"mode": "synthetic", "model": "PCC", "tendon_shortening_mm": command})
    assert response.status_code == 422


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_nonfinite_commands_rejected(literal):
    response = client.post("/api/evaluate", content=f'{{"mode":"synthetic","model":"PCC","tendon_shortening_mm":[{literal},0,0]}}',
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 422


def test_synthetic_reference_uses_saved_provenance():
    if not services.health()["synthetic_artifacts_available"]:
        pytest.skip("Canonical Phase 3 artifacts unavailable")
    response = client.post("/api/evaluate", json={"mode": "synthetic", "model": "FFNN", "tendon_shortening_mm": [5, 5, 0]})
    assert response.status_code == 200
    body = response.json()
    assert body["reference_available"]
    assert body["synthetic_reference_curve_mm"] is not None
    delta = np.asarray(body["selected_endpoint_mm"]) - body["pcc_endpoint_mm"]
    np.testing.assert_allclose(delta, body["predicted_residual_mm"], atol=1e-8)
    assert body["selected_error_norm_mm"] == pytest.approx(
        np.linalg.norm(np.asarray(body["selected_endpoint_mm"]) - body["reference_endpoint_mm"])
    )
    assert "synthetic" in body["source"].lower()


def test_saved_physical_row_and_predictions_match_api():
    adapter = services.physical_adapter("random")
    index = 0
    row = adapter.predictions.iloc[index]
    command = [float(row[f"l{i}"]) / 10 for i in range(1, 4)]
    request = {"mode": "physical", "experiment": "random", "model": "KNN",
               "tendon_shortening_mm": command, "observation_index": index}
    response = client.post("/api/evaluate", json=request)
    assert response.status_code == 200
    body = response.json()
    assert body["observation"]["row_id"] == int(row.row_id)
    np.testing.assert_allclose(body["reference_endpoint_mm"], row[["x_real", "y_real", "z_real"]].to_numpy(float), atol=1e-9)
    np.testing.assert_allclose(body["pcc_endpoint_mm"], row[["x_PCC", "y_PCC", "z_PCC"]].to_numpy(float), atol=1e-5)
    np.testing.assert_allclose(body["selected_endpoint_mm"], row[["x_KNN", "y_KNN", "z_KNN"]].to_numpy(float), atol=1e-5)
    assert body["selected_error_norm_mm"] == pytest.approx(float(row.e_KNN), abs=1e-5)
    assert body["synthetic_reference_curve_mm"] is None
    assert math.isfinite(body["bend_angle_deg"])


def test_observation_index_cannot_be_applied_to_another_command():
    response = client.post("/api/evaluate", json={"mode": "physical", "experiment": "random", "model": "PCC",
                    "tendon_shortening_mm": [0, 0, 0], "observation_index": 0})
    assert response.status_code == 400


def test_aggregate_metrics_are_saved_values():
    adapter = services.physical_adapter("random")
    response = client.get("/api/experiments/random/metrics")
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert len(rows) == len(adapter.metrics)
    for row in rows:
        saved = adapter.metrics.loc[adapter.metrics.method == row["method"]].iloc[0]
        assert row["RMSE_norm"] == pytest.approx(float(saved.RMSE_norm), abs=1e-12)


def test_unknown_experiment_is_not_a_file_path():
    response = client.get("/api/experiments/../../workspace")
    assert response.status_code in (404, 405)
