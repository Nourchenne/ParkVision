"""Prometheus metrics of the predictions, opt-in (PARKVISION_METRICS_ENABLED=true) and aggregate only.

Nothing here identifies an image: only counts, confidences and durations are exposed, the same signals as the JSONL
monitoring (see docs/monitoring.md). The two alert rules of the monitoring (low mean confidence, too many empty
results over the last 20 successful predictions) are exposed as gauges computed on the same window, so that the
Prometheus alert rules in monitoring/prometheus/alerts.yml are the very same rules.
"""
import math
import statistics
import threading
from collections import deque

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from prometheus_client.exposition import CONTENT_TYPE_LATEST
from prometheus_client.process_collector import ProcessCollector

from src.api.schemas import Prediction

CONTENT_TYPE = CONTENT_TYPE_LATEST
# Same window as src/analysis/monitor_report.py (a test checks that they stay equal).
WINDOW = 20
CONFIDENCE_BUCKETS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
LATENCY_BUCKETS = (0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class PredictionMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        # System level (CPU seconds, resident memory, open files...) of the API process: process_* series.
        # They come from /proc, so they exist on Linux (the Docker image) and are absent on Windows or macOS.
        ProcessCollector(registry=self.registry)
        self.predictions = Counter("parkvision_predictions_total", "Predictions by route, model version and outcome",
                                   ["route", "model_version", "status"], registry=self.registry)
        self.places = Counter("parkvision_places_detected_total", "Parking places detected, by class",
                              ["class_name"], registry=self.registry)
        self.empty_results = Counter("parkvision_empty_results_total", "Predictions without any detection",
                                     ["route"], registry=self.registry)
        self.inference = Histogram("parkvision_inference_seconds", "Model inference duration", ["route"],
                                   buckets=LATENCY_BUCKETS, registry=self.registry)
        self.confidence = Histogram("parkvision_confidence_mean", "Mean detection confidence of a prediction",
                                    buckets=CONFIDENCE_BUCKETS, registry=self.registry)
        self.window_size = Gauge("parkvision_window_size", "Successful predictions in the sliding window",
                                 registry=self.registry)
        self.window_confidence = Gauge("parkvision_window_confidence_mean",
                                       "Mean confidence over the sliding window (NaN when nothing was detected)",
                                       registry=self.registry)
        self.window_empty_share = Gauge("parkvision_window_empty_share",
                                        "Share of predictions without detection over the sliding window",
                                        registry=self.registry)
        self._window: deque[tuple[float | None, bool]] = deque(maxlen=WINDOW)
        self._lock = threading.Lock()
        self.window_size.set(0)
        self.window_confidence.set(math.nan)
        self.window_empty_share.set(0)

    def observe(self, route: str, prediction: Prediction) -> None:
        confidences = [d.confidence for d in prediction.detections]
        mean = statistics.fmean(confidences) if confidences else None
        total = prediction.counts.total
        self.predictions.labels(route, prediction.model.version, "ok").inc()
        self.places.labels("space-empty").inc(prediction.counts.empty)
        self.places.labels("space-occupied").inc(prediction.counts.occupied)
        self.inference.labels(route).observe(max(prediction.inference_time_ms, 0.0) / 1000)
        if total == 0:
            self.empty_results.labels(route).inc()
        if mean is not None:
            self.confidence.observe(mean)
        with self._lock:
            self._window.append((mean, total == 0))
            window = list(self._window)
        measured = [value for value, _ in window if value is not None]
        self.window_size.set(len(window))
        self.window_confidence.set(statistics.fmean(measured) if measured else math.nan)
        self.window_empty_share.set(sum(1 for _, empty in window if empty) / len(window))

    def observe_error(self, route: str, model_version: str | None) -> None:
        self.predictions.labels(route, model_version or "unknown", "error").inc()

    def render(self) -> bytes:
        return generate_latest(self.registry)
