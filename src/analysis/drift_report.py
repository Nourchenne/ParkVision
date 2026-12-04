"""Rapport de dérive (Evidently) sur le journal JSONL des prédictions.

    python src/analysis/drift_report.py REFERENCE.jsonl COURANT.jsonl [--html derive.html] [--json derive.json]

REFERENCE est un journal de fonctionnement normal (par exemple la vidéo du domaine PKLot), COURANT le journal à
comparer. Le script compare la distribution des SORTIES du modèle (nombre de détections, part de places occupées,
confiance moyenne et minimale, requêtes sans détection) : l'image n'est jamais enregistrée, la dérive des entrées
ne se mesure donc pas ici (voir docs/derive_evidently.md). Code de sortie 2 si la part de variables en dérive
atteint `--drift-share`, 0 sinon. Lecture seule : les journaux ne sont jamais modifiés.

Evidently est une dépendance OPTIONNELLE (requirements-monitoring.txt) : le reste du projet n'en a pas besoin.
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis.monitor_report import load

FEATURES = ("total", "occupied_share", "conf_mean", "conf_min", "no_detection")
# Une variable est en dérive quand la p-valeur du test statistique d'Evidently est sous ce seuil (valeur par défaut).
P_VALUE_THRESHOLD = 0.05
# Le journal est en dérive quand au moins cette part des variables l'est.
DEFAULT_DRIFT_SHARE = 0.5
MIN_ROWS = 20


def _number(value):
    return math.nan if value is None else float(value)


def to_rows(records: list[dict]) -> list[dict]:
    """Une ligne par prédiction réussie, avec les variables de sortie du modèle (NaN quand il n'y a rien à mesurer)."""
    rows = []
    for record in records:
        if record.get("error") or record.get("total") is None:
            continue
        total = record["total"]
        occupied = record.get("occupied")
        rows.append({
            "total": float(total),
            "occupied_share": math.nan if not total or occupied is None else occupied / total,
            "conf_mean": _number(record.get("conf_mean")),
            "conf_min": _number(record.get("conf_min")),
            "no_detection": float(total == 0),
        })
    return rows


def usable_features(reference: list[dict], current: list[dict]) -> list[str]:
    """Variables mesurées au moins une fois dans les deux journaux : Evidently refuse une colonne entièrement vide
    (par exemple la confiance d'un journal où le modèle ne détecte jamais rien)."""
    def measured(rows, name):
        return any(not math.isnan(row[name]) for row in rows)
    return [name for name in FEATURES if measured(reference, name) and measured(current, name)]


def summarize(snapshot: dict, drift_share: float = DEFAULT_DRIFT_SHARE) -> dict:
    """Résumé lisible d'un rapport Evidently (`snapshot.dict()`) : variables en dérive, p-valeurs, décision."""
    columns = {}
    for metric in snapshot["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":ValueDrift"):
            columns[config["column"]] = {"p_value": float(metric["value"]), "method": config["method"],
                                         "drift": bool(metric["value"] < config["threshold"])}
    drifted = sorted(name for name, item in columns.items() if item["drift"])
    share = len(drifted) / len(columns) if columns else 0.0
    return {"variables": columns, "en_derive": drifted, "part_en_derive": share,
            "derive_detectee": bool(columns) and share >= drift_share, "seuil_part": drift_share}


def build_report(reference: list[dict], current: list[dict], features: list[str], html: Path | None = None):
    """Exécute le rapport Evidently ; renvoie son `dict()`. Importe pandas et evidently seulement ici."""
    import pandas as pd
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=list(features))
    frames = [Dataset.from_pandas(pd.DataFrame(rows, columns=list(features)), data_definition=definition)
              for rows in (current, reference)]
    snapshot = Report([DataDriftPreset(drift_share=DEFAULT_DRIFT_SHARE)]).run(*frames)
    if html is not None:
        snapshot.save_html(str(html))
    return snapshot.dict()


def format_summary(reference_name: str, current_name: str, rows: tuple[int, int], summary: dict) -> str:
    lines = [f"référence : {reference_name} ({rows[0]} prédictions)   courant : {current_name} ({rows[1]} prédictions)"]
    for name in FEATURES:
        item = summary["variables"].get(name)
        if item:
            lines.append(f"  {name:<15} p = {item['p_value']:.2e}  {'DÉRIVE' if item['drift'] else 'stable'}")
    verdict = "DÉRIVE DÉTECTÉE" if summary["derive_detectee"] else "pas de dérive"
    lines.append(f"{verdict} : {len(summary['en_derive'])} variable(s) sur {len(summary['variables'])} "
                 f"({summary['part_en_derive']:.0%}, seuil {summary['seuil_part']:.0%})")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--html", type=Path, help="rapport Evidently complet (plusieurs Mo, non versionné)")
    parser.add_argument("--json", type=Path, help="résumé de la décision, petit, versionnable")
    parser.add_argument("--drift-share", type=float, default=DEFAULT_DRIFT_SHARE)
    args = parser.parse_args(argv)

    reference, current = (to_rows(load(path)) for path in (args.reference, args.current))
    for name, rows in (("référence", reference), ("courant", current)):
        if len(rows) < MIN_ROWS:
            print(f"journal {name} : {len(rows)} prédictions réussies, il en faut au moins {MIN_ROWS}.", file=sys.stderr)
            return 1
    features = usable_features(reference, current)
    skipped = [name for name in FEATURES if name not in features]
    if skipped:
        print(f"variables sans mesure dans un des journaux, ignorées : {', '.join(skipped)}")
    try:
        snapshot = build_report(reference, current, features, args.html)
    except ImportError:
        print("Evidently n'est pas installé : python -m pip install -r requirements-monitoring.txt", file=sys.stderr)
        return 1
    summary = summarize(snapshot, args.drift_share)
    summary["variables_ignorees"] = skipped
    print(format_summary(args.reference.name, args.current.name, (len(reference), len(current)), summary))
    if args.json:
        args.json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 2 if summary["derive_detectee"] else 0


if __name__ == "__main__":
    sys.exit(main())
