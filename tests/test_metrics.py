"""Métriques Prometheus : opt-in, agrégats seulement, mêmes règles que le monitoring, configuration du déploiement."""
import dataclasses
import io
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from src.analysis import monitor_report
from src.api import metrics as metrics_module
from src.api.config import Settings, get_settings
from src.api.main import create_app
from src.api.metrics import PredictionMetrics
from src.api.model_service import ModelInfo, ModelService
from src.api.monitoring import ROUTE_PREDICT, PredictionMonitor
from src.api.schemas import Counts, Detection, ModelSummary, Prediction

ROOT = Path(__file__).resolve().parents[1]


def prediction(confidences=(0.9, 0.7), empty=1, inference_ms=12.5):
    detections = [Detection(class_id=0, class_name="space-empty", confidence=c, bbox=[1, 2, 10, 12])
                  for c in confidences]
    return Prediction(model=ModelSummary(name="ParkVision-Detector", version="7", architecture="yolov8s"),
                      counts=Counts(empty=empty, occupied=len(detections) - empty, total=len(detections)),
                      detections=detections, inference_time_ms=inference_ms)


def sample(metrics, name, **labels):
    """Valeur d'un échantillon du registre, ou None s'il n'existe pas."""
    return metrics.registry.get_sample_value(name, labels or None)


# --- métriques -------------------------------------------------------------------------------

def test_a_prediction_updates_counters_histograms_and_the_window():
    metrics = PredictionMetrics()
    metrics.observe(ROUTE_PREDICT, prediction())
    assert sample(metrics, "parkvision_predictions_total", route="/predict", model_version="7", status="ok") == 1
    assert sample(metrics, "parkvision_places_detected_total", class_name="space-empty") == 1
    assert sample(metrics, "parkvision_places_detected_total", class_name="space-occupied") == 1
    assert sample(metrics, "parkvision_inference_seconds_sum", route="/predict") == pytest.approx(0.0125)
    assert sample(metrics, "parkvision_confidence_mean_sum") == pytest.approx(0.8)
    assert sample(metrics, "parkvision_window_size") == 1
    assert sample(metrics, "parkvision_window_confidence_mean") == pytest.approx(0.8)
    assert sample(metrics, "parkvision_window_empty_share") == 0


def test_a_prediction_without_detection_counts_as_empty_and_has_no_confidence():
    metrics = PredictionMetrics()
    metrics.observe(ROUTE_PREDICT, prediction(confidences=(), empty=0))
    assert sample(metrics, "parkvision_empty_results_total", route="/predict") == 1
    assert sample(metrics, "parkvision_confidence_mean_count") == 0
    assert sample(metrics, "parkvision_window_empty_share") == 1
    assert sample(metrics, "parkvision_window_confidence_mean") != sample(metrics, "parkvision_window_confidence_mean")  # NaN


def test_errors_are_counted_but_do_not_enter_the_window():
    metrics = PredictionMetrics()
    metrics.observe_error(ROUTE_PREDICT, "7")
    metrics.observe_error(ROUTE_PREDICT, None)
    assert sample(metrics, "parkvision_predictions_total", route="/predict", model_version="7", status="error") == 1
    assert sample(metrics, "parkvision_predictions_total", route="/predict", model_version="unknown",
                  status="error") == 1
    assert sample(metrics, "parkvision_window_size") == 0


def test_the_window_matches_the_monitoring_rules_exactly():
    assert metrics_module.WINDOW == monitor_report.WINDOW == 20
    metrics = PredictionMetrics()
    records = []
    for index in range(30):
        found = index % 3 != 0  # une prédiction sur trois sans détection
        conf = (0.4, 0.5) if found else ()
        metrics.observe(ROUTE_PREDICT, prediction(confidences=conf, empty=0))
        records.append({"error": False, "total": len(conf), "conf_mean": 0.45 if found else None})
    window = records[-monitor_report.WINDOW:]
    expected_empty = sum(1 for r in window if r["total"] == 0) / len(window)
    assert sample(metrics, "parkvision_window_size") == 20
    assert sample(metrics, "parkvision_window_empty_share") == pytest.approx(expected_empty)
    assert sample(metrics, "parkvision_window_confidence_mean") == pytest.approx(0.45)
    # et la règle d'alerte du rapport décide comme les seuils de alerts.yml (voir plus bas)
    assert monitor_report.check_window(window) == [monitor_report.RULE_CONFIDENCE]


def test_the_exposition_has_no_image_data_and_no_unbounded_label():
    metrics = PredictionMetrics()
    metrics.observe(ROUTE_PREDICT, prediction())
    # Les séries `process_*` (CPU, mémoire, descripteurs de fichiers) sont celles de la bibliothèque : on contrôle les nôtres.
    text = "\n".join(line for line in metrics.render().decode("utf-8").splitlines() if "parkvision_" in line)
    assert "parkvision_predictions_total" in text
    labels = set(re.findall(r"(\w+)=\"", text))
    assert labels <= {"route", "model_version", "status", "class_name", "le"}  # que des étiquettes bornées
    assert not re.search(r"path|file|image_name|filename", text.replace("parkvision_", ""), re.IGNORECASE)


def test_the_exposition_is_valid_prometheus_text_format():
    from prometheus_client.parser import text_string_to_metric_families
    metrics = PredictionMetrics()
    metrics.observe(ROUTE_PREDICT, prediction())
    families = {family.name for family in text_string_to_metric_families(metrics.render().decode("utf-8"))}
    assert {"parkvision_predictions", "parkvision_inference_seconds", "parkvision_window_size"} <= families


# --- intégration dans le moniteur ------------------------------------------------------------

def test_the_monitor_feeds_the_metrics_even_without_a_journal(tmp_path):
    metrics = PredictionMetrics()
    monitor = PredictionMonitor(None, 10_000, metrics)
    monitor.record(ROUTE_PREDICT, prediction())
    monitor.record_error(ROUTE_PREDICT, "7")
    assert sample(metrics, "parkvision_predictions_total", route="/predict", model_version="7", status="ok") == 1
    assert sample(metrics, "parkvision_predictions_total", route="/predict", model_version="7", status="error") == 1
    assert list(tmp_path.iterdir()) == []  # aucun fichier créé


def test_a_metrics_failure_never_breaks_the_inference(tmp_path, caplog):
    class Broken:
        def observe(self, *args):
            raise RuntimeError("boom")

        observe_error = observe

    log = tmp_path / "p.jsonl"
    monitor = PredictionMonitor(log, 10_000, Broken())
    monitor.record(ROUTE_PREDICT, prediction())
    monitor.record_error(ROUTE_PREDICT, "7")
    assert len(log.read_text(encoding="utf-8").splitlines()) == 2  # le journal est écrit malgré tout


def settings(tmp_path, **changes):
    base = Settings("https://example.invalid/mlflow", "ParkVision-Detector", "champion", 10 * 1024 * 1024, tmp_path,
                    "WARNING")
    return dataclasses.replace(base, **changes)


def test_from_settings_is_off_unless_one_of_the_two_is_enabled(tmp_path):
    assert PredictionMonitor.from_settings(settings(tmp_path)) is None
    only_metrics = PredictionMonitor.from_settings(settings(tmp_path, metrics_enabled=True))
    assert only_metrics.metrics is not None and only_metrics.path is None
    both = PredictionMonitor.from_settings(settings(tmp_path, metrics_enabled=True, monitoring_enabled=True,
                                                    monitoring_log=tmp_path / "p.jsonl"))
    assert both.metrics is not None and both.path == tmp_path / "p.jsonl"
    only_log = PredictionMonitor.from_settings(settings(tmp_path, monitoring_enabled=True,
                                                        monitoring_log=tmp_path / "p.jsonl"))
    assert only_log.metrics is None


def test_the_environment_variable_is_strict_and_off_by_default(monkeypatch):
    monkeypatch.delenv("PARKVISION_METRICS_ENABLED", raising=False)
    assert get_settings().metrics_enabled is False
    monkeypatch.setenv("PARKVISION_METRICS_ENABLED", "true")
    assert get_settings().metrics_enabled is True
    monkeypatch.setenv("PARKVISION_METRICS_ENABLED", "yes")
    with pytest.raises(ValueError):
        get_settings()


# --- point d'accès /metrics ------------------------------------------------------------------

class FakeModel:
    def predict(self, frame):
        path = frame.iloc[0]["image_path"]
        detections = [{"class_id": 0, "confidence": 0.94, "xyxy": [1.0, 2.0, 11.0, 12.0]},
                      {"class_id": 1, "confidence": 0.8, "xyxy": [3.0, 4.0, 13.0, 14.0]}]
        return pd.DataFrame([{"image_path": path, "empty_count": 1, "occupied_count": 1,
                              "detections_json": json.dumps(detections)}])


def client_for(tmp_path, **changes):
    info = ModelInfo("ParkVision-Detector", "7", "yolov8s", "a" * 32, "models:/ParkVision-Detector/7", "champion")
    service = ModelService(FakeModel(), info)
    return TestClient(create_app(settings(tmp_path, **changes), lambda _: service))


def image():
    stream = io.BytesIO()
    Image.new("RGB", (32, 24)).save(stream, format="JPEG")
    return stream.getvalue()


def test_metrics_endpoint_is_absent_by_default(tmp_path):
    with client_for(tmp_path) as client:
        assert client.get("/metrics").status_code == 404
        assert "/metrics" not in client.get("/openapi.json").text


def test_metrics_endpoint_exposes_the_predictions_when_enabled(tmp_path):
    with client_for(tmp_path, metrics_enabled=True) as client:
        for _ in range(3):
            assert client.post("/predict", files={"file": ("p.jpg", image(), "image/jpeg")}).status_code == 200
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        body = response.text
        assert 'parkvision_predictions_total{model_version="7",route="/predict",status="ok"} 3.0' in body
        assert "parkvision_window_size 3.0" in body
        assert "/metrics" not in client.get("/openapi.json").text  # pas dans la doc de l'API
        # aucune image ne reste, aucun journal n'est créé par les seules métriques
        assert list(tmp_path.iterdir()) == []


def test_a_failing_model_is_counted_as_an_error(tmp_path):
    class Failing:
        def predict(self, frame):
            raise RuntimeError("private details")

    info = ModelInfo("ParkVision-Detector", "7", "yolov8s", "a" * 32, "models:/ParkVision-Detector/7", "champion")
    app = create_app(settings(tmp_path, metrics_enabled=True), lambda _: ModelService(Failing(), info))
    with TestClient(app) as client:
        assert client.post("/predict", files={"file": ("p.jpg", image(), "image/jpeg")}).status_code == 500
        assert 'status="error"} 1.0' in client.get("/metrics").text


def test_the_serving_requirements_and_the_ci_install_the_client_library():
    assert "prometheus-client==0.21.1" in (ROOT / "requirements-serving.txt").read_text(encoding="utf-8")
    assert "prometheus-client==0.21.1" in (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")


def test_system_metrics_of_the_process_come_from_the_standard_collector_without_a_new_dependency():
    import os
    import sys

    metrics = PredictionMetrics()
    text = metrics.render().decode("utf-8")
    assert "parkvision_predictions_total" in text  # les métriques du modèle restent exposées
    if sys.platform.startswith("linux") and os.path.isdir("/proc"):
        # CPU, mémoire résidente : celles du conteneur Docker de l'API
        assert sample(metrics, "process_cpu_seconds_total") > 0
        assert sample(metrics, "process_resident_memory_bytes") > 0
        assert sample(metrics, "process_open_fds") is not None
    else:
        assert "process_resident_memory_bytes" not in text  # pas de /proc : absentes, sans erreur
