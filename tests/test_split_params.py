"""params.yaml : lecture des paramètres du découpage, valeurs par défaut identiques à l'ancien code en dur."""
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from src.data import split_params as sp

ROOT = Path(__file__).resolve().parents[1]


def legacy_split(days, seed=42):
    """Le calcul qui était écrit en dur dans prepare_split.py avant params.yaml."""
    days = sorted(set(days))
    random.Random(seed).shuffle(days)
    end_train = round(0.70 * len(days))
    end_valid = round(0.90 * len(days))
    return {"train": days[:end_train], "valid": days[end_train:end_valid], "test": days[end_valid:]}


def some_days(count):
    start = date(2012, 9, 11)
    return [start + timedelta(days=offset) for offset in range(count)]


# --- valeurs par défaut et reproductibilité ------------------------------------------------------

def test_defaults_are_the_values_that_used_to_be_hard_coded():
    assert sp.DEFAULTS == {"seed": 42, "train_end": 0.70, "valid_end": 0.90}


def test_the_repository_params_file_carries_the_defaults():
    assert sp.load_split_params(ROOT / "params.yaml") == sp.DEFAULTS


@pytest.mark.parametrize("count", [3, 10, 37, 98, 101])
def test_default_assignment_is_identical_to_the_legacy_computation(count):
    days = some_days(count)
    params = sp.load_split_params(ROOT / "params.yaml")
    assert sp.assign_days(days, **params) == legacy_split(days)


def test_assignment_is_complete_and_disjoint():
    days = some_days(98)
    groups = sp.assign_days(days, 42, 0.70, 0.90)
    assert sorted(day for group in groups.values() for day in group) == days
    assert [len(groups[name]) for name in ("train", "valid", "test")] == [69, 19, 10]


def test_a_different_seed_gives_a_different_split():
    days = some_days(98)
    assert sp.assign_days(days, 42, 0.70, 0.90) != sp.assign_days(days, 43, 0.70, 0.90)
    assert sp.assign_days(days, 43, 0.70, 0.90) == legacy_split(days, seed=43)


def test_proportions_move_the_cut_points():
    groups = sp.assign_days(some_days(100), 42, 0.50, 0.75)
    assert [len(groups[name]) for name in ("train", "valid", "test")] == [50, 25, 25]


# --- lecture du fichier --------------------------------------------------------------------------

def write(tmp_path, text):
    path = tmp_path / "params.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_file_gives_the_defaults(tmp_path):
    assert sp.load_split_params(tmp_path / "absent.yaml") == sp.DEFAULTS


def test_values_are_read_from_the_prepare_split_section(tmp_path):
    path = write(tmp_path, "prepare_split:\n  seed: 7\n  train_end: 0.6\n  valid_end: 0.8\n")
    assert sp.load_split_params(path) == {"seed": 7, "train_end": 0.6, "valid_end": 0.8}


def test_a_missing_key_keeps_its_default(tmp_path):
    assert sp.load_split_params(write(tmp_path, "prepare_split:\n  seed: 7\n")) == {
        "seed": 7, "train_end": 0.70, "valid_end": 0.90}


def test_other_sections_are_ignored(tmp_path):
    path = write(tmp_path, "train:\n  epochs: 50\nprepare_split:\n  seed: 5\n")
    assert sp.load_split_params(path)["seed"] == 5


def test_comments_blank_lines_and_inline_comments_are_ignored(tmp_path):
    path = write(tmp_path, "# en-tête\n\nprepare_split:   # section\n  # note\n  seed: 9   # graine\n")
    assert sp.load_split_params(path)["seed"] == 9


@pytest.mark.parametrize(("text", "message"), [
    ("prepare_split:\n  seed: 4.2\n", "seed doit être un entier"),
    ("prepare_split:\n  seed: true\n", "seed doit être un entier"),
    ("prepare_split:\n  seed: abc\n", "seed doit être un entier"),
    ("prepare_split:\n  train_end: high\n", "train_end doit être un nombre"),
    ("prepare_split:\n  train_end: 0.9\n  valid_end: 0.7\n", "0 < train_end < valid_end < 1"),
    ("prepare_split:\n  train_end: 0.0\n", "0 < train_end < valid_end < 1"),
    ("prepare_split:\n  valid_end: 1.0\n", "0 < train_end < valid_end < 1"),
    ("prepare_split:\n  sedd: 42\n", "inconnu"),
])
def test_invalid_values_are_rejected(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        sp.load_split_params(write(tmp_path, text))


@pytest.mark.parametrize("text", [
    "prepare_split: 5\n",            # une section ne porte pas de valeur
    "  seed: 42\n",                   # paramètre hors section
    "prepare_split:\n  seed\n",       # pas de deux-points
    "prepare_split:\n  nested:\n    deep: 1\n",  # niveaux imbriqués non pris en charge
    "prepare_split:\n\tseed: 42\n",   # tabulation
])
def test_unsupported_syntax_is_reported_with_its_line(tmp_path, text):
    with pytest.raises(ValueError, match="params.yaml"):
        sp.load_split_params(write(tmp_path, text))


def test_the_reader_agrees_with_pyyaml_on_the_repository_file():
    yaml = pytest.importorskip("yaml")
    text = (ROOT / "params.yaml").read_text(encoding="utf-8")
    assert sp.parse_params(text) == yaml.safe_load(text)


def test_scalars():
    assert [sp.parse_scalar(v) for v in ("42", "0.7", "true", "false", "'texte'", '"autre"')] == [
        42, 0.7, True, False, "texte", "autre"]


# --- branchement DVC ----------------------------------------------------------------------------

def test_dvc_watches_the_parameters_and_the_helper_module():
    yaml = pytest.importorskip("yaml")
    stage = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]["prepare_split"]
    assert stage["params"] == ["prepare_split.seed", "prepare_split.train_end", "prepare_split.valid_end"]
    assert "src/data/split_params.py" in stage["deps"]
    declared = yaml.safe_load((ROOT / "params.yaml").read_text(encoding="utf-8"))["prepare_split"]
    assert {f"prepare_split.{key}" for key in declared} == set(stage["params"])


def test_the_script_no_longer_hard_codes_the_seed_or_the_proportions():
    source = (ROOT / "src" / "data" / "prepare_split.py").read_text(encoding="utf-8")
    assert "load_split_params" in source and "assign_days" in source
    assert "SEED =" not in source and "0.70" not in source and "0.90" not in source


def test_the_stage_needs_no_third_party_package():
    source = (ROOT / "src" / "data" / "split_params.py").read_text(encoding="utf-8")
    assert "import yaml" not in source  # DVC runs the bare `python` found on PATH
