"""Pile Prometheus + Grafana : configuration cohérente avec l'API et avec les règles d'alerte du monitoring."""
import json
import re
from pathlib import Path

import pytest

from src.analysis import monitor_report
from src.api.metrics import PredictionMetrics

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
PROMETHEUS = ROOT / "monitoring" / "prometheus"
GRAFANA = ROOT / "monitoring" / "grafana"


def load_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def exposed_names():
    """Noms de séries réellement exposés par l'API (en ajoutant un échantillon à chaque métrique)."""
    metrics = PredictionMetrics()
    metrics.observe_error("/predict", "1")
    names = {m.name for m in metrics.registry.collect()}
    names |= {f"{name}_{suffix}" for name in list(names) for suffix in ("total", "bucket", "sum", "count")}
    return names | {"up", "ALERTS"}


@pytest.fixture(scope="module")
def rules():
    groups = load_yaml(PROMETHEUS / "alerts.yml")["groups"]
    return {rule["alert"]: rule for group in groups for rule in group["rules"]}


def metric_names(expression):
    return set(re.findall(r"\b(parkvision_\w+)", expression))


def test_prometheus_scrapes_the_backend_metrics_endpoint():
    config = load_yaml(PROMETHEUS / "prometheus.yml")
    (job,) = config["scrape_configs"]
    assert job["job_name"] == "parkvision-backend" and job["metrics_path"] == "/metrics"
    assert job["static_configs"][0]["targets"] == ["backend:8000"]
    assert "/etc/prometheus/alerts.yml" in config["rule_files"]


def test_every_alert_has_severity_and_description_and_uses_exposed_metrics(rules, exposed_names):
    assert set(rules) == {"ParkVisionLowConfidence", "ParkVisionEmptyResults", "ParkVisionInferenceErrors",
                          "ParkVisionBackendDown"}
    for name, rule in rules.items():
        assert rule["labels"]["severity"] in {"warning", "critical"}, name
        assert rule["annotations"]["summary"] and rule["annotations"]["description"], name
        assert metric_names(rule["expr"]) <= exposed_names, name


def test_the_two_monitoring_rules_have_the_same_window_and_thresholds_as_the_report(rules):
    confidence = rules["ParkVisionLowConfidence"]["expr"]
    empty = rules["ParkVisionEmptyResults"]["expr"]
    window = monitor_report.WINDOW
    assert f"parkvision_window_size >= {window}" in confidence and f"parkvision_window_size >= {window}" in empty
    assert f"parkvision_window_confidence_mean < {monitor_report.CONFIDENCE_THRESHOLD}" in confidence
    assert f"parkvision_window_empty_share > {monitor_report.EMPTY_SHARE_THRESHOLD}" in empty


def test_the_dashboard_is_valid_and_queries_only_exposed_metrics(exposed_names):
    dashboard = json.loads((GRAFANA / "dashboards" / "parkvision.json").read_text(encoding="utf-8"))
    assert dashboard["uid"] == "parkvision-predictions" and len(dashboard["panels"]) >= 6
    assert len({panel["id"] for panel in dashboard["panels"]}) == len(dashboard["panels"])
    names = set()
    for panel in dashboard["panels"]:
        assert panel["datasource"]["uid"] == "prometheus"
        for target in panel["targets"]:
            names |= metric_names(target["expr"])
    assert names and names <= exposed_names
    for needed in ("parkvision_window_confidence_mean", "parkvision_window_empty_share",
                   "parkvision_inference_seconds_bucket", "parkvision_predictions_total"):
        assert needed in names


def test_grafana_is_provisioned_with_the_prometheus_datasource_and_the_dashboard_folder():
    source = load_yaml(GRAFANA / "provisioning" / "datasources" / "prometheus.yml")["datasources"][0]
    assert source["uid"] == "prometheus" and source["url"] == "http://prometheus:9090"
    provider = load_yaml(GRAFANA / "provisioning" / "dashboards" / "dashboards.yml")["providers"][0]
    assert provider["options"]["path"] == "/var/lib/grafana/dashboards"


@pytest.fixture(scope="module")
def compose():
    return load_yaml(ROOT / "docker-compose.yml")


def test_the_monitoring_services_are_an_opt_in_profile_with_pinned_images(compose):
    services = compose["services"]
    for name in ("prometheus", "grafana"):
        assert services[name]["profiles"] == ["monitoring"]
        assert re.search(r":v?\d+\.\d+\.\d+$", services[name]["image"]), "image épinglée"
    assert "profiles" not in services["backend"] and "profiles" not in services["frontend"]


def test_every_published_port_is_bound_to_the_loopback_address(compose):
    for name, service in compose["services"].items():
        for port in service.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (name, port)


def test_the_backend_exposes_metrics_inside_the_compose_network(compose):
    assert compose["services"]["backend"]["environment"]["PARKVISION_METRICS_ENABLED"] == "true"
    assert compose["services"]["prometheus"]["depends_on"] == ["backend"]
    assert set(compose["services"]["prometheus"]["networks"]) == {"parkvision-net"}


def test_the_mounted_configuration_files_exist_and_are_read_only(compose):
    for name in ("prometheus", "grafana"):
        for volume in compose["services"][name]["volumes"]:
            source, mode = volume.split(":")[0], volume.rsplit(":", 1)[-1]
            if source.startswith("./"):
                assert (ROOT / source).exists(), volume
                assert mode == "ro", volume
    assert {"parkvision-prometheus-data", "parkvision-grafana-data"} <= set(compose["volumes"])


def test_the_grafana_password_comes_from_the_environment_and_sign_up_is_off(compose):
    environment = compose["services"]["grafana"]["environment"]
    assert environment["GF_SECURITY_ADMIN_PASSWORD"].startswith("${GRAFANA_ADMIN_PASSWORD")
    assert environment["GF_USERS_ALLOW_SIGN_UP"] == "false"
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GRAFANA_ADMIN_PASSWORD" in example and "PARKVISION_METRICS_ENABLED" in example


def test_the_documentation_matches_the_configuration(rules):
    doc = (ROOT / "docs" / "monitoring_prometheus.md").read_text(encoding="utf-8")
    for alert in rules:
        assert alert in doc
    for target in re.findall(r"\]\(([\w./-]+\.(?:md|yml))\)", doc):
        assert (ROOT / "docs" / target).exists(), target
    assert "docker compose --profile monitoring up" in doc and "PARKVISION_METRICS_ENABLED" in doc
    assert "monitoring_prometheus.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "monitoring_prometheus.md" in (ROOT / "docs" / "monitoring.md").read_text(encoding="utf-8")


def test_the_dashboard_shows_the_system_level_cpu_and_memory_of_the_api():
    dashboard = json.loads((GRAFANA / "dashboards" / "parkvision.json").read_text(encoding="utf-8"))
    expressions = " ".join(target["expr"] for panel in dashboard["panels"] for target in panel["targets"])
    assert "process_cpu_seconds_total" in expressions and "process_resident_memory_bytes" in expressions
    assert len({panel["id"] for panel in dashboard["panels"]}) == len(dashboard["panels"]) == 10
