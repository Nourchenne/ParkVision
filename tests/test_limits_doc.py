"""docs/limites_mlops.md : chaque exigence non couverte porte sa contrepartie, sa justification et son chemin."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "limites_mlops.md"

REQUIREMENTS = [
    ("1.", "Déploiement continu"),
    ("2.", "Réentraînement automatique"),
    ("3.", "Séparation en environnements"),
    ("4.", "Alertes Prometheus et Grafana"),
    ("5.", "Détection de dérive"),
    ("6.", "Validation croisée"),
]


@pytest.fixture(scope="module")
def sections():
    text = DOC.read_text(encoding="utf-8")
    parts = re.split(r"^## ", text, flags=re.MULTILINE)[1:]
    return {part.split("\n", 1)[0]: part for part in parts}


def section(sections, number, title):
    matches = [body for heading, body in sections.items() if heading.startswith(number) and title in heading]
    assert len(matches) == 1, f"section {number} {title}"
    return matches[0]


@pytest.mark.parametrize(("number", "title"), REQUIREMENTS)
def test_each_uncovered_requirement_has_what_was_done_why_and_how_to_finish(sections, number, title):
    body = section(sections, number, title)
    assert "Ce qui est en place" in body
    assert re.search(r"Pourquoi ce n'est (pas|pas outillé)", body) or "Pourquoi ce n'est pas" in body
    assert "Pour aller jusqu'au bout" in body


def test_the_summary_table_lists_the_six_requirements():
    text = DOC.read_text(encoding="utf-8")
    table = text.split("## 1.")[0]
    for keyword in ("Déploiement continu", "Réentraînement automatique", "dev / staging / prod",
                    "Prometheus + Grafana", "Evidently, Alibi Detect", "Validation croisée"):
        assert keyword in table
    assert len(re.findall(r"^\| [1-6] \|", table, flags=re.MULTILINE)) == 6


def test_the_drift_section_states_that_monitoring_already_detects_a_shift_with_the_measured_proof(sections):
    body = section(sections, "5.", "dérive")
    assert "une détection de dérive, simplement pas outillée" in body
    monitoring = (ROOT / "docs" / "monitoring.md").read_text(encoding="utf-8")
    for figure in ("0,939", "97,2 %", "298 fenêtres sur 298", "40,7"):
        assert figure in body and figure in monitoring  # the proof quoted here is the one measured there
    assert "pas sur les **entrées**" in body  # and the limit of that detection is stated


def test_the_quality_gate_thresholds_quoted_are_those_of_the_configuration():
    yaml = pytest.importorskip("yaml")
    gate = yaml.safe_load((ROOT / "configs" / "model_quality.yaml").read_text(encoding="utf-8"))["quality_gate"]
    text = DOC.read_text(encoding="utf-8")
    assert gate["min_map50_95"] == 0.85 and "0,85" in text
    assert gate["max_mae_empty"] == 0.35 and "0,35" in text
    assert gate["max_mae_occupied"] == 0.25 and "0,25" in text
    assert gate["min_exact_count_accuracy"] == 0.74 and "74 %" in text
    policy = yaml.safe_load((ROOT / "configs" / "registry_policy.yaml").read_text(encoding="utf-8"))
    assert policy["promotion"]["enabled"] is False and "promotion.enabled: false" in text


def test_the_relative_links_point_to_existing_documents():
    for target in re.findall(r"\]\(([\w./-]+\.md)\)", DOC.read_text(encoding="utf-8")):
        assert (DOC.parent / target).is_file(), target


def test_the_document_names_the_tools_the_requirements_ask_for():
    text = DOC.read_text(encoding="utf-8")
    for name in ("Prometheus", "Grafana", "Alertmanager", "Evidently", "Alibi Detect", "validation croisée",
                 "dev / staging / prod"):
        assert name.lower() in text.lower(), name
