"""Flux Prefect : reprises, échec définitif, journal des échecs, décision finale. Exécute de vrais flux Prefect locaux."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

pytest.importorskip("prefect")

from prefect import flow
from prefect.testing.utilities import prefect_test_harness

ROOT = Path(__file__).resolve().parents[1]
FLOW_PATH = ROOT / "orchestration" / "parkvision_flow.py"


@pytest.fixture(scope="module")
def module():
    spec = importlib.util.spec_from_file_location("parkvision_flow_resilience", FLOW_PATH)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded


@pytest.fixture(scope="module", autouse=True)
def prefect_server():
    with prefect_test_harness():
        yield


@pytest.fixture
def failure_log(tmp_path, monkeypatch):
    path = tmp_path / "failures.jsonl"
    monkeypatch.setenv("PARKVISION_FAILURE_LOG", str(path))
    return path


def fast(task):
    """La même tâche, avec les mêmes options, mais sans attendre 10 s entre deux essais."""
    return task.with_options(retry_delay_seconds=[0, 0])


def failing(returncode=3):
    return subprocess.CalledProcessError(returncode, ["dvc", "repro"])


# --- configuration -----------------------------------------------------------------------------

def test_the_stage_tasks_retry_with_growing_delays_and_have_a_timeout(module):
    for stage_task in (module.run_prepare_split, module.run_prepare_yolo):
        assert stage_task.retries == 2
        assert stage_task.retry_delay_seconds == [10, 60]
        assert stage_task.timeout_seconds == 1800
        assert module.record_failure in stage_task.on_failure_hooks
    assert module.RETRY_DELAYS_SECONDS == sorted(module.RETRY_DELAYS_SECONDS)  # délais croissants


def test_run_stage_turns_a_failed_command_into_an_error_that_names_the_stage(module):
    with mock.patch.object(module.subprocess, "run", side_effect=failing(7)), \
            pytest.raises(module.StageFailed) as caught:
        module.run_stage("prepare_yolo")
    assert caught.value.stage == "prepare_yolo" and caught.value.returncode == 7
    assert "prepare_yolo" in str(caught.value) and "7" in str(caught.value)
    assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)


# --- reprise après un échec passager -----------------------------------------------------------

def test_a_transient_failure_is_retried_and_the_flow_succeeds(module, failure_log):
    attempts = []

    def flaky(command, **kwargs):
        attempts.append(command[-1])
        if len(attempts) == 1:
            raise failing()

    @flow
    def one_stage():
        return fast(module.run_prepare_split)(return_state=True)

    with mock.patch.object(module.subprocess, "run", side_effect=flaky):
        state = one_stage()
    assert state.is_completed()
    assert attempts == ["prepare_split", "prepare_split"]  # un échec, puis la réussite à la reprise
    assert not failure_log.exists()  # un échec repris n'est pas un échec définitif


# --- échec définitif ---------------------------------------------------------------------------

def test_a_permanent_failure_stops_the_flow_and_is_recorded_once(module, failure_log):
    calls = []

    def always_failing(command, **kwargs):
        calls.append(command[-1])
        raise failing(9)

    @flow
    def pipeline():
        fast(module.run_prepare_split)()
        calls.append("NEXT STAGE REACHED")
        fast(module.run_prepare_yolo)()

    with mock.patch.object(module.subprocess, "run", side_effect=always_failing):
        state = pipeline(return_state=True)
    assert state.is_failed()
    assert calls == ["prepare_split"] * 3  # l'essai initial et les deux reprises, puis l'arrêt
    entries = [json.loads(line) for line in failure_log.read_text(encoding="utf-8").splitlines()]
    assert len(entries) == 1  # le hook ne s'exécute qu'une fois, pas à chaque essai
    assert entries[0]["task"] == "prepare_split" and entries[0]["stage"] == "prepare_split"
    assert entries[0]["returncode"] == 9 and entries[0]["error"].startswith("StageFailed")
    assert entries[0]["at_utc"].endswith("+00:00")


def test_an_unwritable_failure_log_does_not_hide_the_task_failure(module, tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("PARKVISION_FAILURE_LOG", str(blocker / "sub" / "failures.jsonl"))

    @flow
    def one_stage():
        return fast(module.run_prepare_split)(return_state=True)

    with mock.patch.object(module.subprocess, "run", side_effect=failing()):
        assert one_stage(return_state=True).is_failed()


def test_describe_failure_handles_errors_without_stage_information(module):
    entry = module.describe_failure("some_task", ValueError("boom"))
    assert entry["stage"] is None and entry["returncode"] is None and entry["error"] == "ValueError: boom"
    assert module.describe_failure("some_task", None)["error"] == "unknown"


# --- décision d'entraînement continu -----------------------------------------------------------

def test_the_decision_task_reports_the_decision_without_failing_the_flow(module, failure_log):
    @flow
    def decide():
        return module.run_training_decision(return_state=True)

    state = decide()
    assert state.is_completed()
    decision = state.result()
    assert decision["reentrainement_demande"] is False and decision["promotion_automatique"] is False
    assert failure_log.with_name("training_decision.json").is_file()  # écrit hors du dépôt


def test_a_decision_that_cannot_be_produced_fails_loudly_and_is_recorded(module, failure_log):
    @flow
    def decide():
        return module.run_training_decision(return_state=True)

    broken = subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="entrée invalide")
    with mock.patch.object(module.subprocess, "run", return_value=broken):
        assert decide(return_state=True).is_failed()
    assert json.loads(failure_log.read_text(encoding="utf-8").splitlines()[0])["stage"] == "training_decision"


def test_the_flow_can_skip_the_decision(module):
    order = []
    with mock.patch.object(module, "run_prepare_split", side_effect=lambda: order.append("split")), \
            mock.patch.object(module, "run_prepare_yolo", side_effect=lambda: order.append("yolo")), \
            mock.patch.object(module, "run_training_decision", side_effect=lambda: order.append("decision")):
        module.parkvision_pipeline.fn(run_decision=False)
    assert order == ["split", "yolo"]
