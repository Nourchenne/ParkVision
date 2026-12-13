"""Relance tout le pipeline depuis un clone neuf, en une seule commande (Windows, Linux, macOS).

    python scripts/pipeline.py              # données, checkpoint du champion, dvc repro, métriques
    python scripts/pipeline.py --no-pull    # données déjà présentes : ne télécharge rien

Étapes :
1. `dvc pull` des données brutes (PKLot, `data/raw.dvc`) depuis DagsHub ;
2. checkpoint du champion depuis le Model Registry (`src/models/fetch_champion.py`), s'il manque ;
3. `dvc repro` : prepare_split, prepare_yolo, puis l'évaluation finale sur le lot de test
   (l'étape `train` est marquée `frozen` : elle tourne sur GPU, hors de cette machine) ;
4. `dvc metrics show`.

Prérequis : environnement `requirements-training.txt` activé, jeton DagsHub dans `.dvc/config.local`
(`dvc remote modify dagshub --local ...`) et dans `.env` (MLFLOW_TRACKING_USERNAME / PASSWORD).
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAMPION = ROOT / "models" / "champion.pt"


def plan(pull: bool, champion_present: bool) -> list[tuple[str, list[str]]]:
    """Commands to run, in order, as (title, argv)."""
    python = sys.executable
    steps = []
    if pull:
        steps.append(("Données brutes (DVC, DagsHub)", [python, "-m", "dvc", "pull", "-r", "dagshub", "data/raw.dvc"]))
    if not champion_present:
        steps.append(("Checkpoint du champion (Model Registry)", [python, "src/models/fetch_champion.py"]))
    steps.append(("Pipeline DVC", [python, "-m", "dvc", "repro"]))
    steps.append(("Métriques", [python, "-m", "dvc", "metrics", "show"]))
    return steps


def run(steps: list[tuple[str, list[str]]], runner=subprocess.run) -> int:
    for number, (title, command) in enumerate(steps, start=1):
        print(f"\n[{number}/{len(steps)}] {title} : {' '.join(command[1:])}", flush=True)
        code = runner(command, cwd=ROOT).returncode
        if code != 0:
            print(f"Échec à l'étape {number} ({title}), code {code}. Les étapes suivantes ne sont pas lancées.")
            return code
    print("\nPipeline terminé.")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-pull", action="store_true", help="ne pas télécharger les données brutes")
    args = parser.parse_args(argv)
    return run(plan(pull=not args.no_pull, champion_present=CHAMPION.is_file()))


if __name__ == "__main__":
    sys.exit(main())
