"""Entraînement continu minimal : la décision, ses garde-fous et le workflow manuel qui la porte."""
import json
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

from src.analysis import monitor_report
from src.models import continuous_training as ct

ROOT = Path(__file__).resolve().parents[1]
GATE = {"min_map50_95": 0.85, "max_mae_empty": 0.35, "max_mae_occupied": 0.25, "min_exact_count_accuracy": 0.74}
SETTINGS = {"evaluation": {"metrics_prefix": "propre_"}, "candidate": {"max_mae_increase": 0.05}}
POLICY = {"promotion": {"enabled": False}}


def metrics(empty=0.17, occupied=0.20):
    return {"propre_mae_libres": empty, "propre_mae_occupees": occupied}


def write_log(path, count, conf=0.9, total=40):
    record = {"error": False, "total": total, "occupied": 1 if total else 0, "conf_mean": conf if total else None}
    path.write_text("\n".join(json.dumps(record) for _ in range(count)) + "\n", encoding="utf-8")
    return path


# --- quality gate ------------------------------------------------------------------------------

def test_a_champion_within_the_gate_passes_and_the_unmeasured_thresholds_are_reported():
    result = ct.check_gate(metrics(), GATE, "propre_")
    assert result["ok"] is True
    assert [c["seuil"] for c in result["controles"]] == ["max_mae_empty", "max_mae_occupied"]
    assert result["non_evalues"] == ["min_map50_95", "min_exact_count_accuracy"]


def test_a_champion_above_a_limit_fails_the_gate():
    result = ct.check_gate(metrics(occupied=0.26), GATE, "propre_")
    assert result["ok"] is False
    failed = [c for c in result["controles"] if not c["ok"]]
    assert [c["seuil"] for c in failed] == ["max_mae_occupied"]
    assert ct.check_gate(metrics(empty=0.35), GATE, "propre_")["ok"] is True  # la limite elle-même est acceptée


@pytest.mark.parametrize("bad", [None, "0.1", True, float("nan"), -1.0])
def test_an_absent_or_invalid_metric_is_refused_not_ignored(bad):
    with pytest.raises(ValueError, match="propre_mae_libres"):
        ct.check_gate({"propre_mae_libres": bad, "propre_mae_occupees": 0.1}, GATE, "propre_")


def test_the_real_evaluation_of_the_champion_passes_the_real_gate():
    gate = yaml.safe_load((ROOT / "configs" / "model_quality.yaml").read_text(encoding="utf-8"))["quality_gate"]
    real = json.loads((ROOT / "reports" / "evaluation_test" / "metrics.json").read_text(encoding="utf-8"))
    assert ct.check_gate(real, gate, "propre_")["ok"] is True
    assert ct.check_gate(real, gate, "")["ok"] is False  # le lot complet contient les labels faux : MAE de 10,7


# --- journaux ----------------------------------------------------------------------------------

def test_a_healthy_log_raises_no_alert_and_a_failing_one_raises_the_monitoring_rules(tmp_path):
    healthy = ct.check_logs([write_log(tmp_path / "ok.jsonl", 30)])[0]
    assert healthy == {"journal": "ok.jsonl", "predictions": 30, "evaluable": True, "alerte": False,
                       "regles": [], "premiere_prediction": None, "positions_en_alerte": 0}
    empty = ct.check_logs([write_log(tmp_path / "vide.jsonl", 30, total=0)])[0]
    assert empty["alerte"] and empty["regles"] == [monitor_report.RULE_EMPTY]
    assert empty["premiere_prediction"] == monitor_report.WINDOW
    low = ct.check_logs([write_log(tmp_path / "bas.jsonl", 30, conf=0.3)])[0]
    assert low["regles"] == [monitor_report.RULE_CONFIDENCE]


def test_a_log_shorter_than_the_window_is_not_evaluable_and_never_triggers(tmp_path):
    (item,) = ct.check_logs([write_log(tmp_path / "court.jsonl", monitor_report.WINDOW - 1, total=0)])
    assert item["evaluable"] is False and item["alerte"] is False


# --- décision ----------------------------------------------------------------------------------

def decide(tmp_path, champion=None, logs=(), candidate=None):
    return ct.decide(champion or metrics(), list(logs), candidate, GATE, SETTINGS, POLICY)


def test_no_retraining_when_the_champion_is_within_the_gate_and_the_logs_are_quiet(tmp_path):
    decision = decide(tmp_path, logs=[write_log(tmp_path / "ok.jsonl", 30)])
    assert decision["reentrainement_demande"] is False and decision["raisons"] == []
    assert decision["promotion_automatique"] is False and "candidat" not in decision


def test_a_failed_gate_or_an_alerting_log_each_ask_for_a_retraining(tmp_path):
    by_gate = decide(tmp_path, champion=metrics(empty=0.5))
    assert by_gate["reentrainement_demande"] and "quality gate" in by_gate["raisons"][0]
    by_log = decide(tmp_path, logs=[write_log(tmp_path / "vide.jsonl", 30, total=0)])
    assert by_log["reentrainement_demande"] and "vide.jsonl" in by_log["raisons"][0]
    both = decide(tmp_path, champion=metrics(empty=0.5), logs=[write_log(tmp_path / "vide.jsonl", 30, total=0)])
    assert len(both["raisons"]) == 2


# --- candidat ----------------------------------------------------------------------------------

def test_a_candidate_is_eligible_only_if_it_passes_the_gate_and_is_not_clearly_worse(tmp_path):
    better = decide(tmp_path, candidate=metrics(0.10, 0.12))["candidat"]
    assert better["eligible"] is True and better["raisons_de_refus"] == []
    slightly_worse = decide(tmp_path, candidate=metrics(0.20, 0.24))["candidat"]  # +0.03 et +0.04 : dans la tolérance
    assert slightly_worse["eligible"] is True
    worse = decide(tmp_path, candidate=metrics(0.25, 0.20))["candidat"]  # +0.08 sur les libres : hors tolérance
    assert worse["eligible"] is False and "propre_mae_libres" in worse["raisons_de_refus"][0]
    failing = decide(tmp_path, champion=metrics(0.34, 0.24), candidate=metrics(0.36, 0.24))["candidat"]
    assert failing["eligible"] is False and "quality gate" in failing["raisons_de_refus"][0]


# --- ligne de commande -------------------------------------------------------------------------

def test_the_command_line_writes_the_decision_and_the_exit_code_follows_the_flag(tmp_path, capsys):
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text(json.dumps(metrics(empty=0.9)), encoding="utf-8")
    output = tmp_path / "decision.json"
    assert ct.main(["--metrics", str(metrics_file), "--output", str(output)]) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["reentrainement_demande"] is True
    assert "Réentraînement demandé : OUI" in capsys.readouterr().out
    assert ct.main(["--metrics", str(metrics_file), "--fail-if-retrain"]) == 2


def test_invalid_input_gives_exit_code_1_and_a_message(tmp_path, capsys):
    broken = tmp_path / "metrics.json"
    broken.write_text(json.dumps({"propre_mae_libres": "x"}), encoding="utf-8")
    assert ct.main(["--metrics", str(broken)]) == 1
    assert "entrée invalide" in capsys.readouterr().err
    assert ct.main(["--metrics", str(tmp_path / "absent.json")]) == 1


def test_the_script_never_touches_the_registry_or_starts_a_training():
    source = (ROOT / "src" / "models" / "continuous_training.py").read_text(encoding="utf-8")
    code = re.sub(r'""".*?"""', "", source, flags=re.DOTALL)
    for forbidden in ("mlflow", "registry", "train(", "subprocess", "requests", "urllib", "open("):
        assert forbidden not in code.replace("registry_policy", "").replace("POLICY_FILE", ""), forbidden


def test_the_committed_reports_give_the_documented_decision():
    real = ct.decide(ct.read_metrics(ct.DEFAULT_METRICS),
                     [ROOT / "reports" / "monitoring" / "demo_in_domain.jsonl",
                      ROOT / "reports" / "monitoring" / "out_of_domain.jsonl"],
                     None, GATE, ct.read_yaml(ct.CT_FILE), ct.read_yaml(ct.POLICY_FILE))
    assert real["champion"]["ok"] is True
    alerts = {item["journal"]: item["alerte"] for item in real["journaux"]}
    assert alerts == {"demo_in_domain.jsonl": False, "out_of_domain.jsonl": True}
    assert real["reentrainement_demande"] is True and real["promotion_automatique"] is False


# --- workflow ----------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load((ROOT / ".github" / "workflows" / "continuous-training.yml").read_text(encoding="utf-8"))


def test_the_workflow_is_weekly_or_manual_and_only_opens_an_issue_besides_reading(workflow):
    triggers = workflow.get("on") or workflow.get(True)
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert triggers["schedule"] == [{"cron": "0 6 * * 1"}]
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["jobs"]["decide"]["permissions"] == {"contents": "read", "issues": "write"}
    assert "secrets." not in (ROOT / ".github" / "workflows" / "continuous-training.yml").read_text(encoding="utf-8")


def test_the_workflow_passes_inputs_through_the_environment_not_into_the_script_text(workflow):
    steps = workflow["jobs"]["decide"]["steps"]
    run = next(step for step in steps if "continuous_training.py" in step.get("run", ""))
    assert "${{" not in run["run"]  # pas d'injection possible par une entrée
    assert set(run["env"]) == {"LOG", "CANDIDATE"}
    assert "reports/monitoring/demo_in_domain.jsonl" in run["env"]["LOG"]  # a scheduled run has no inputs
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@v\d+", step["uses"]), step["uses"]


def test_the_workflow_default_log_exists_and_the_decision_is_published(workflow):
    default = workflow[True if True in workflow else "on"]["workflow_dispatch"]["inputs"]["log"]["default"]
    assert (ROOT / default).is_file()
    text = (ROOT / ".github" / "workflows" / "continuous-training.yml").read_text(encoding="utf-8")
    assert "GITHUB_STEP_SUMMARY" in text and "upload-artifact" in text


def test_the_configuration_is_complete():
    settings = ct.read_yaml(ct.CT_FILE)
    assert settings["evaluation"]["metrics_prefix"] == "propre_"
    assert 0 < settings["candidate"]["max_mae_increase"] < 0.25
    assert ct.read_yaml(ct.POLICY_FILE)["promotion"]["enabled"] is False


def test_the_documentation_matches_the_decision_and_is_linked():
    doc = (ROOT / "docs" / "entrainement_continu.md").read_text(encoding="utf-8")
    assert "0,35" in doc and "0,25" in doc and "0,05" in doc and "confiance_basse, resultats_vides" in doc
    for target in re.findall(r"\]\(([\w./-]+\.(?:md|yml|py|yaml))\)", doc):
        assert (ROOT / "docs" / target).exists(), target
    assert "entrainement_continu.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "entrainement_continu.md" in (ROOT / "docs" / "limites_mlops.md").read_text(encoding="utf-8")


def test_the_workflow_opens_at_most_one_issue_and_only_when_a_retraining_is_requested(workflow):
    step = next(step for step in workflow["jobs"]["decide"]["steps"] if "gh issue" in step.get("run", ""))
    assert "reentrainement_demande" in step["run"] and "gh issue list --state open" in step["run"]
    assert step["run"].index("gh issue list") < step["run"].index("gh issue create")
    assert "${{" not in step["run"] and step["env"]["GH_TOKEN"] == "${{ github.token }}"
    text = (ROOT / ".github" / "workflows" / "continuous-training.yml").read_text(encoding="utf-8")
    assert "train.py" not in text and "mlflow" not in text.lower()  # it never trains and never touches the registry
