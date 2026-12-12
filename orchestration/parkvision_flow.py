"""Prefect flow that orchestrates the ParkVision DVC data pipeline and the continuous-training decision.

Usage:
    prefect server start                    # terminal 1, laisser tourner
    python orchestration/parkvision_flow.py # terminal 2

Gestion des erreurs (voir docs/orchestration.md) :
- chaque étape DVC est REPRISE deux fois en cas d'échec, avec un délai croissant (10 s puis 60 s) : une coupure
  réseau passagère vers le stockage DVC se corrige seule ;
- chaque tâche a un délai maximal (TASK_TIMEOUT_SECONDS) : une étape bloquée est interrompue, pas attendue sans fin ;
- un échec DÉFINITIF (reprises épuisées) est enregistré par `record_failure` avec l'étape, le code de retour et
  l'heure, et le flux s'arrête : l'étape suivante ne démarre pas sur des données incomplètes ;
- la dernière tâche, la décision d'entraînement continu, ne fait que LIRE ; elle ne réentraîne rien.
"""

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from prefect import flow, get_run_logger, task

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Deux reprises, avec un délai croissant en secondes.
RETRIES = 2
RETRY_DELAYS_SECONDS = [10, 60]
# Une étape DVC ne doit pas dépasser une demi-heure.
TASK_TIMEOUT_SECONDS = 1800
DECISION_TIMEOUT_SECONDS = 300
FAILURE_LOG_ENV = "PARKVISION_FAILURE_LOG"


class StageFailed(RuntimeError):
    """Une commande du pipeline a échoué ; garde l'étape et le code de retour pour le diagnostic."""

    def __init__(self, stage: str, returncode: int):
        super().__init__(f"stage '{stage}' failed with exit code {returncode}")
        self.stage = stage
        self.returncode = returncode


def failure_log_path() -> Path:
    configured = os.getenv(FAILURE_LOG_ENV)
    return Path(configured) if configured else Path.home() / ".parkvision" / "orchestration" / "failures.jsonl"


def describe_failure(task_name: str, error: BaseException | None) -> dict:
    """Résumé d'un échec définitif, prêt à être écrit dans le journal des échecs."""
    return {
        "at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": task_name,
        "stage": getattr(error, "stage", None),
        "returncode": getattr(error, "returncode", None),
        "error": f"{type(error).__name__}: {error}" if error is not None else "unknown",
    }


def record_failure(task, task_run, state) -> None:
    """Hook `on_failure` : appelé une seule fois, quand les reprises sont épuisées."""
    error = state.result(raise_on_failure=False)
    entry = describe_failure(task.name, error if isinstance(error, BaseException) else None)
    path = failure_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:  # un journal illisible ne doit pas masquer l'échec de la tâche
        pass
    get_run_logger().error("Task '%s' failed for good after its retries: %s", task.name, entry["error"])


def dvc_command(stage: str) -> list[str]:
    """Build the `dvc repro` command for one stage of dvc.yaml."""
    return [sys.executable, "-m", "dvc", "repro", stage]


def run_stage(stage: str) -> None:
    """Run one DVC stage from the project root (DVC skips it if up to date)."""
    try:
        subprocess.run(dvc_command(stage), cwd=PROJECT_ROOT, check=True)
    except subprocess.CalledProcessError as error:
        raise StageFailed(stage, error.returncode) from error


TASK_OPTIONS = {
    "retries": RETRIES,
    "retry_delay_seconds": RETRY_DELAYS_SECONDS,
    "timeout_seconds": TASK_TIMEOUT_SECONDS,
    "on_failure": [record_failure],
}


@task(name="prepare_split", **TASK_OPTIONS)
def run_prepare_split() -> None:
    run_stage("prepare_split")


@task(name="prepare_yolo", **TASK_OPTIONS)
def run_prepare_yolo() -> None:
    run_stage("prepare_yolo")


def decision_command(output: Path) -> list[str]:
    return [sys.executable, str(PROJECT_ROOT / "src" / "models" / "continuous_training.py"), "--output", str(output)]


@task(name="training_decision", timeout_seconds=DECISION_TIMEOUT_SECONDS, on_failure=[record_failure])
def run_training_decision() -> dict:
    """Lit l'évaluation du champion et décide s'il faut réentraîner (sans rien entraîner ni promouvoir)."""
    output = failure_log_path().with_name("training_decision.json")  # hors du dépôt : un flux ne salit pas Git
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(decision_command(output), cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise StageFailed("training_decision", result.returncode)
    decision = json.loads(output.read_text(encoding="utf-8"))
    log = get_run_logger()
    if decision["reentrainement_demande"]:
        log.warning("Retraining requested: %s", "; ".join(decision["raisons"]))
    else:
        log.info("No retraining needed")
    return decision


@flow(name="parkvision-pipeline")
def parkvision_pipeline(run_decision: bool = True) -> None:
    run_prepare_split()
    run_prepare_yolo()
    if run_decision:
        run_training_decision()


if __name__ == "__main__":
    parkvision_pipeline()
