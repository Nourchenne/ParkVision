"""Entraînement continu minimal : décide s'il faut réentraîner, et si un candidat peut remplacer le champion.

    python src/models/continuous_training.py [--metrics reports/evaluation_test/metrics.json]
        [--log journal.jsonl ...] [--candidate-metrics metrics_candidat.json] [--output decision.json]

Trois signaux, tous lus dans des fichiers déjà produits par le projet (aucun réseau, aucun secret) :
1. la dernière évaluation du champion est comparée au quality gate de configs/model_quality.yaml ;
2. les journaux de prédictions déclenchent-ils une règle d'alerte du monitoring (confiance basse, résultats vides) ;
3. si un candidat est fourni : passe-t-il le même quality gate sans être sensiblement moins bon que le champion.

Le script ne lance PAS d'entraînement (il exige un GPU et les données, voir docs/training_workflow.md et
Dockerfile.training) et ne change JAMAIS le registre : la promotion reste manuelle
(configs/registry_policy.yaml). Il produit une décision lisible. Code de sortie : 0 (décision produite),
1 (entrée invalide), 2 si `--fail-if-retrain` et qu'un réentraînement est demandé.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.analysis import monitor_report

ROOT = Path(__file__).resolve().parents[2]
GATE_FILE = ROOT / "configs" / "model_quality.yaml"
CT_FILE = ROOT / "configs" / "continuous_training.yaml"
POLICY_FILE = ROOT / "configs" / "registry_policy.yaml"
DEFAULT_METRICS = ROOT / "reports" / "evaluation_test" / "metrics.json"

# Seuil du quality gate -> métrique de l'évaluation (libres = classe space-empty). Les deux autres seuils du gate
# (mAP50-95 et exactitude du compte) viennent de la validation, pas du fichier metrics.json de l'évaluation finale.
GATE_METRICS = {"max_mae_empty": "mae_libres", "max_mae_occupied": "mae_occupees"}
NOT_IN_EVALUATION = ("min_map50_95", "min_exact_count_accuracy")


def read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path.name}: un objet YAML est attendu")
    return data


def read_metrics(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"{path.name}: un objet JSON est attendu")
    return data


def metric(metrics: dict, prefix: str, name: str) -> float:
    key = prefix + name
    value = metrics.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"métrique absente ou invalide : {key}")
    return float(value)


def check_gate(metrics: dict, gate: dict, prefix: str) -> dict:
    """Compare les erreurs de comptage de l'évaluation aux seuils du quality gate."""
    checks = []
    for threshold, name in GATE_METRICS.items():
        value, limit = metric(metrics, prefix, name), float(gate[threshold])
        checks.append({"seuil": threshold, "metrique": prefix + name, "valeur": round(value, 4),
                       "limite": limit, "ok": value <= limit})
    return {"ok": all(item["ok"] for item in checks), "controles": checks,
            "non_evalues": [name for name in NOT_IN_EVALUATION if name in gate]}


def check_logs(paths: list[Path]) -> list[dict]:
    """Applique les règles d'alerte du monitoring à chaque journal de prédictions."""
    results = []
    for path in paths:
        records = monitor_report.load(path)
        successful = [r for r in records if not r.get("error")]
        item = {"journal": path.name, "predictions": len(successful)}
        if len(successful) < monitor_report.WINDOW:
            item.update(evaluable=False, alerte=False)
        else:
            alerts = monitor_report.rolling_alerts(records)
            rules = sorted({rule for _, fired in alerts for rule in fired})
            item.update(evaluable=True, alerte=bool(alerts), regles=rules,
                        premiere_prediction=alerts[0][0] if alerts else None, positions_en_alerte=len(alerts))
        results.append(item)
    return results


def compare_candidate(champion: dict, candidate: dict, gate: dict, prefix: str, max_increase: float) -> dict:
    gate_result = check_gate(candidate, gate, prefix)
    reasons = [] if gate_result["ok"] else ["le candidat ne passe pas le quality gate"]
    comparisons = []
    for name in GATE_METRICS.values():
        old, new = metric(champion, prefix, name), metric(candidate, prefix, name)
        worse = new > old + max_increase
        comparisons.append({"metrique": prefix + name, "champion": round(old, 4), "candidat": round(new, 4),
                            "tolerance": max_increase, "ok": not worse})
        if worse:
            reasons.append(f"{prefix + name} : {new:.3f} contre {old:.3f} pour le champion (tolérance {max_increase})")
    return {"eligible": not reasons, "raisons_de_refus": reasons, "quality_gate": gate_result,
            "comparaison": comparisons}


def decide(champion_metrics: dict, logs: list[Path], candidate_metrics: dict | None,
           gate: dict, settings: dict, policy: dict) -> dict:
    prefix = settings["evaluation"]["metrics_prefix"]
    champion_gate = check_gate(champion_metrics, gate, prefix)
    drift = check_logs(logs)
    reasons = []
    if not champion_gate["ok"]:
        reasons.append("le champion ne passe plus le quality gate sur la dernière évaluation")
    for item in drift:
        if item["alerte"]:
            reasons.append(f"le journal {item['journal']} déclenche {', '.join(item['regles'])} "
                           f"(dès la prédiction n°{item['premiere_prediction']})")
    decision = {
        "reentrainement_demande": bool(reasons), "raisons": reasons,
        "champion": champion_gate, "journaux": drift,
        "promotion_automatique": bool(policy.get("promotion", {}).get("enabled", False)),
    }
    if candidate_metrics is not None:
        decision["candidat"] = compare_candidate(champion_metrics, candidate_metrics, gate, prefix,
                                                 float(settings["candidate"]["max_mae_increase"]))
    return decision


def summary(decision: dict) -> str:
    lines = ["Réentraînement demandé : " + ("OUI" if decision["reentrainement_demande"] else "non")]
    lines += [f"  - {reason}" for reason in decision["raisons"]]
    for check in decision["champion"]["controles"]:
        lines.append(f"champion : {check['metrique']} = {check['valeur']} (limite {check['limite']}) "
                     f"{'ok' if check['ok'] else 'HORS LIMITE'}")
    if decision["champion"]["non_evalues"]:
        lines.append("non évalués ici : " + ", ".join(decision["champion"]["non_evalues"]))
    for item in decision["journaux"]:
        if not item["evaluable"]:
            lines.append(f"journal {item['journal']} : {item['predictions']} prédictions, règles non évaluables")
        else:
            lines.append(f"journal {item['journal']} : " + (f"ALERTE ({', '.join(item['regles'])})"
                                                          if item["alerte"] else "aucune alerte"))
    if "candidat" in decision:
        candidate = decision["candidat"]
        lines.append("candidat : " + ("ÉLIGIBLE à une promotion manuelle" if candidate["eligible"] else "refusé"))
        lines += [f"  - {reason}" for reason in candidate["raisons_de_refus"]]
    lines.append("promotion : " + ("automatique" if decision["promotion_automatique"] else "manuelle (jamais par ce script)"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS, help="évaluation du champion")
    parser.add_argument("--log", type=Path, action="append", default=[], help="journal de prédictions (répétable)")
    parser.add_argument("--candidate-metrics", type=Path, help="évaluation d'un candidat, même format")
    parser.add_argument("--output", type=Path, help="écrit la décision en JSON")
    parser.add_argument("--fail-if-retrain", action="store_true")
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # accents lisibles aussi sur une console Windows
    try:
        gate = read_yaml(GATE_FILE)["quality_gate"]
        decision = decide(read_metrics(args.metrics), args.log,
                          read_metrics(args.candidate_metrics) if args.candidate_metrics else None,
                          gate, read_yaml(CT_FILE), read_yaml(POLICY_FILE))
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        print(f"entrée invalide : {error}", file=sys.stderr)
        return 1
    print(summary(decision))
    if args.output:
        args.output.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 2 if decision["reentrainement_demande"] and args.fail_if_retrain else 0


if __name__ == "__main__":
    sys.exit(main())
