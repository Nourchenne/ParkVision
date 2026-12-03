"""Paramètres du découpage par journée, lus dans params.yaml (racine du dépôt).

DVC surveille ces valeurs (section `params:` de dvc.yaml) : modifier la graine ou les
proportions dans params.yaml relance l'étape `prepare_split`.

Les valeurs par défaut sont celles qui étaient écrites en dur dans prepare_split.py : le
manifeste existant reste reproductible à l'identique.
"""
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARAMS_FILE = ROOT / "params.yaml"
SECTION = "prepare_split"

# train_end et valid_end sont des positions cumulées dans la liste des journées mélangées :
# train = [0, train_end), valid = [train_end, valid_end), test = [valid_end, fin].
DEFAULTS = {"seed": 42, "train_end": 0.70, "valid_end": 0.90}


def parse_scalar(value: str):
    """Entier, flottant, booléen, sinon texte (guillemets retirés)."""
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    if value in ("true", "false"):
        return value == "true"
    return value.strip("\"'")


def parse_params(text: str) -> dict:
    """Lit le sous-ensemble de YAML de params.yaml : `section:` puis `  clé: valeur`, avec commentaires.

    Volontairement sans PyYAML : DVC lance `python` tel qu'il est dans le PATH, et l'étape
    prepare_split ne doit dépendre d'aucun paquet tiers.
    """
    data: dict[str, dict] = {}
    section = None
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if "	" in line:
            raise ValueError(f"params.yaml ligne {number} : tabulation non prise en charge")
        indent = len(line) - len(line.lstrip(" "))
        key, separator, value = line.strip().partition(":")
        value = value.strip()
        if not separator or not key:
            raise ValueError(f"params.yaml ligne {number} : « clé: valeur » attendu")
        if indent == 0:
            if value:
                raise ValueError(f"params.yaml ligne {number} : une section ne porte pas de valeur")
            section = data.setdefault(key, {})
        elif section is None or not value:
            raise ValueError(f"params.yaml ligne {number} : un paramètre doit être « clé: valeur » dans une section")
        else:
            section[key] = parse_scalar(value)
    return data


def load_split_params(path: Path = PARAMS_FILE) -> dict:
    """Lit la section `prepare_split` de params.yaml ; une clé absente prend sa valeur par défaut."""
    values = dict(DEFAULTS)
    if path.is_file():
        data = parse_params(path.read_text(encoding="utf-8"))
        section = data.get(SECTION) or {}
        if not isinstance(section, dict):
            raise ValueError(f"params.yaml : la section {SECTION} doit être un dictionnaire")
        unknown = set(section) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"params.yaml : paramètre(s) inconnu(s) dans {SECTION} : {sorted(unknown)}")
        values.update(section)
    seed, train_end, valid_end = values["seed"], values["train_end"], values["valid_end"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("params.yaml : seed doit être un entier")  # noqa: TRY004 - invalid configuration value
    for name, value in (("train_end", train_end), ("valid_end", valid_end)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"params.yaml : {name} doit être un nombre")  # noqa: TRY004 - invalid configuration value
    if not 0 < train_end < valid_end < 1:
        raise ValueError("params.yaml : il faut 0 < train_end < valid_end < 1")
    return {"seed": seed, "train_end": float(train_end), "valid_end": float(valid_end)}


def assign_days(days: list, seed: int, train_end: float, valid_end: float) -> dict[str, list]:
    """Mélange les journées (graine fixe) puis les répartit en train / valid / test."""
    ordered = sorted(set(days))
    random.Random(seed).shuffle(ordered)
    end_train = round(train_end * len(ordered))
    end_valid = round(valid_end * len(ordered))
    return {
        "train": ordered[:end_train],
        "valid": ordered[end_train:end_valid],
        "test": ordered[end_valid:],
    }
