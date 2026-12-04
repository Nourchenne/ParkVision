"""Rapport de dérive : variables de sortie, décision et garde-fous, sans dépendre d'Evidently."""
import json
import math

from src.analysis import drift_report as drift


def record(total=40, occupied=10, conf_mean=0.9, conf_min=0.7, error=False):
    return {"error": error, "total": None if error else total, "occupied": None if error else occupied,
            "conf_mean": conf_mean, "conf_min": conf_min}


def test_rows_skip_errors_and_keep_the_output_variables():
    rows = drift.to_rows([record(), record(error=True)])
    assert len(rows) == 1
    assert rows[0] == {"total": 40.0, "occupied_share": 0.25, "conf_mean": 0.9, "conf_min": 0.7, "no_detection": 0.0}


def test_an_image_without_detection_has_nothing_to_measure_but_is_flagged():
    row = drift.to_rows([record(total=0, occupied=0, conf_mean=None, conf_min=None)])[0]
    assert row["no_detection"] == 1.0 and row["total"] == 0.0
    assert all(math.isnan(row[name]) for name in ("occupied_share", "conf_mean", "conf_min"))


def test_a_variable_never_measured_in_one_journal_is_ignored():
    detecting = drift.to_rows([record()])
    silent = drift.to_rows([record(total=0, occupied=0, conf_mean=None, conf_min=None)])
    assert drift.usable_features(detecting, silent) == ["total", "no_detection"]
    assert drift.usable_features(detecting, detecting) == list(drift.FEATURES)


def snapshot(p_values, threshold=0.05):
    metrics = [{"config": {"type": "evidently:metric_v2:DriftedColumnsCount"}, "value": {}}]
    metrics += [{"config": {"type": "evidently:metric_v2:ValueDrift", "column": name, "method": "K-S p_value",
                            "threshold": threshold}, "value": value} for name, value in p_values.items()]
    return {"metrics": metrics}


def test_the_decision_follows_the_share_of_drifting_variables():
    summary = drift.summarize(snapshot({"total": 1e-9, "conf_mean": 0.001, "conf_min": 0.4, "no_detection": 0.9}))
    assert summary["en_derive"] == ["conf_mean", "total"] and summary["part_en_derive"] == 0.5
    assert summary["derive_detectee"] is True  # la moitié des variables suffit
    calm = drift.summarize(snapshot({"total": 1e-9, "conf_mean": 0.3, "conf_min": 0.4, "no_detection": 0.9}))
    assert calm["derive_detectee"] is False
    strict = drift.summarize(snapshot({"total": 1e-9, "conf_mean": 0.001}), drift_share=1.0)
    assert strict["derive_detectee"] is True
    assert drift.summarize(snapshot({}))["derive_detectee"] is False


def test_the_summary_is_json_serializable_and_readable():
    summary = drift.summarize(snapshot({"total": 1e-9, "conf_mean": 0.3}))
    json.dumps(summary)
    text = drift.format_summary("ref.jsonl", "now.jsonl", (37, 317), summary)
    assert "DÉRIVE" in text and "stable" in text and "37 prédictions" in text and "1 variable(s) sur 2" in text


def write_log(path, count):
    path.write_text("\n".join(json.dumps({"total": 40, "occupied": 10, "conf_mean": 0.9, "conf_min": 0.7,
                                          "error": False}) for _ in range(count)) + "\n", encoding="utf-8")
    return path


def test_a_journal_that_is_too_short_is_refused(tmp_path, capsys):
    ref, cur = write_log(tmp_path / "ref.jsonl", 30), write_log(tmp_path / "cur.jsonl", 5)
    assert drift.main([str(ref), str(cur)]) == 1
    assert "au moins 20" in capsys.readouterr().err


def test_main_reports_and_returns_the_exit_code_from_the_summary(tmp_path, monkeypatch, capsys):
    ref, cur = write_log(tmp_path / "ref.jsonl", 30), write_log(tmp_path / "cur.jsonl", 30)
    monkeypatch.setattr(drift, "build_report", lambda reference, current, features, html=None:
                        snapshot({name: 1e-9 for name in features}))
    out = tmp_path / "derive.json"
    assert drift.main([str(ref), str(cur), "--json", str(out)]) == 2
    assert json.loads(out.read_text(encoding="utf-8"))["derive_detectee"] is True
    assert "DÉRIVE DÉTECTÉE" in capsys.readouterr().out
    monkeypatch.setattr(drift, "build_report", lambda reference, current, features, html=None:
                        snapshot({name: 0.9 for name in features}))
    assert drift.main([str(ref), str(cur)]) == 0


def test_a_missing_evidently_gives_an_install_hint_not_a_traceback(tmp_path, monkeypatch, capsys):
    ref, cur = write_log(tmp_path / "ref.jsonl", 30), write_log(tmp_path / "cur.jsonl", 30)

    def missing(*args, **kwargs):
        raise ImportError("evidently")
    monkeypatch.setattr(drift, "build_report", missing)
    assert drift.main([str(ref), str(cur)]) == 1
    assert "requirements-monitoring.txt" in capsys.readouterr().err


def test_the_requirements_pin_evidently_with_a_compatible_pandas():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "requirements-monitoring.txt").read_text(encoding="utf-8")
    assert "evidently==0.7.23" in text and "pandas>=2.2,<3" in text


def test_the_committed_summary_matches_the_documented_result():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    summary = json.loads((root / "reports" / "monitoring" / "derive.json").read_text(encoding="utf-8"))
    assert summary["derive_detectee"] is True and summary["part_en_derive"] == 1.0
    doc = (root / "docs" / "derive_evidently.md").read_text(encoding="utf-8")
    assert "5 variables sur 5" in doc and "9,4e-51" in doc
    assert f"{summary['variables']['total']['p_value']:.1e}" == "9.4e-51"
