"""Etape evaluate de DVC : lot test, sous-ensemble propre, contrat par lot, export du champion."""
import csv
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from src.analysis import analyze_errors as analysis
from src.analysis import validation_contract as contract

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- jeu de donnees synthetique --------------------------------------------------------------------

IMAGES = [  # (nom, jour, lot, classes annotees)
    ("2012-09-10_10_00_00.jpg", "2012-09-10", "train", [0, 1]),
    ("2012-09-14_10_00_00.jpg", "2012-09-14", "valid", [0, 1]),
    ("2012-09-15_10_00_00.jpg", "2012-09-15", "valid", [0, 0]),
    ("2012-10-13_10_00_00.jpg", "2012-10-13", "test", [0, 1]),
    ("2012-10-14_10_00_00.jpg", "2012-10-14", "test", [1, 1]),
    ("2012-10-30_10_00_00.jpg", "2012-10-30", "test", [0, 0]),  # journee a labels faux
]
BOXES = [(0.25, 0.5, 0.2, 0.4), (0.75, 0.5, 0.2, 0.4)]  # centre x, y, largeur, hauteur (normalises)


def build_root(root):
    manifest = root / "data" / "processed" / "split_manifest.csv"
    manifest.parent.mkdir(parents=True)
    rows = []
    for name, day, split, classes in IMAGES:
        folder = root / "data" / "raw" / split
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 50)).save(folder / "images" / name)
        (folder / "labels" / (Path(name).stem + ".txt")).write_text(
            "\n".join(f"{cls} {' '.join(map(str, box))}" for cls, box in zip(classes, BOXES, strict=True)),
            encoding="utf-8")
        rows.append({"image": f"data/raw/{split}/images/{name}", "date": day, "split": split})
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "date", "split"])
        writer.writeheader()
        writer.writerows(rows)
    (root / "data" / "raw.dvc").write_text("outs: []\n", encoding="utf-8")
    audit = root / "journees.csv"
    audit.write_text("date,verification\n2012-10-30,labels_faux\n2012-10-12,vide_reel\n2012-10-13,\n", encoding="utf-8")
    weights = root / "champion.pt"
    weights.write_bytes(b"weights")
    protocol = root / "protocol.yaml"
    protocol.write_text("split: test\nmanifest_sha256: x\nimages: 3\nconfidence: 0.25\nnms_iou: 0.7\n"
                        "matching_iou: 0.5\nimgsz: 640\n", encoding="utf-8")
    return manifest, audit, weights, protocol


def perfect_predict(weights, images, conf, nms_iou, imgsz, device, batch):
    """Le modele predit exactement les labels, sauf le jour a labels faux ou il predit l'inverse."""
    for path in images:
        label = path.parent.parent / "labels" / f"{path.stem}.txt"
        for_flip = path.name.startswith("2012-10-30")
        predictions = []
        for line in label.read_text(encoding="utf-8").splitlines():
            cls, cx, cy, w, h = line.split()
            cls = int(cls) ^ int(for_flip)
            predictions.append((cls, ((float(cx) - float(w) / 2) * 100, (float(cy) - float(h) / 2) * 50,
                                      (float(cx) + float(w) / 2) * 100, (float(cy) + float(h) / 2) * 50), 0.9))
        yield path, predictions


def run_main(monkeypatch, root, *args):
    monkeypatch.setattr(analysis, "ROOT", root)
    monkeypatch.setattr(analysis, "predict", perfect_predict)
    monkeypatch.setattr(analysis.subprocess, "check_output", lambda *a, **k: "abc123\n")
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(__version__="0.0-test"))
    monkeypatch.setattr(sys, "argv", ["analyze_errors.py", *map(str, args)])
    analysis.main()


# --- lot et sous-ensemble propre -------------------------------------------------------------------

def test_split_images_are_read_from_the_manifest(tmp_path, monkeypatch):
    manifest, *_ = build_root(tmp_path)
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    assert [p.name for p in analysis.read_split_images(manifest, "test")] == [
        "2012-10-13_10_00_00.jpg", "2012-10-14_10_00_00.jpg", "2012-10-30_10_00_00.jpg"]
    assert analysis.read_valid_images(manifest) == analysis.read_split_images(manifest, "valid")
    with pytest.raises(ValueError, match="Lot inconnu"):
        analysis.read_split_images(manifest, "autre")


def test_the_mislabelled_days_come_from_the_audit(tmp_path):
    _, audit, *_ = build_root(tmp_path)
    assert analysis.read_mislabelled_days(audit) == {"2012-10-30"}


def test_clean_subset_excludes_the_mislabelled_days_and_counts_their_errors_out():
    rows = [analysis.count_row(name, [(0, A)], [(0, A, 0.9)]) for name, A in
            (("2012-10-13_x.jpg", (0, 0, 9, 9)), ("2012-10-30_y.jpg", (0, 0, 9, 9)))]
    rows[1]["libres_predites"] = 0  # image a labels faux : prediction differente
    details = [{"image": "2012-10-30_y.jpg", "type": "confusion"}, {"image": "2012-10-13_x.jpg", "type": "oubli"}]
    clean = analysis.clean_subset_summary(rows, details, {"2012-10-30"})
    assert clean["images_evaluees"] == 1 and clean["images_exclues"] == 1
    assert clean["jours_exclus"] == ["2012-10-30"] and clean["mae_libres"] == 0
    assert clean["erreurs_par_type"] == {"oubli": 1, "fausse_detection": 0, "double_detection": 0, "confusion": 0}


def test_metrics_payload_is_flat_and_numeric():
    summary = {"images_evaluees": 3, "mae_libres": 0.5, "poids": "x.pt", "erreurs_par_type": {"oubli": 2},
               "sous_ensemble_propre": {"images_evaluees": 2, "erreurs_par_type": {"oubli": 1}, "jours_exclus": ["d"]}}
    assert analysis.metrics_payload(summary) == {
        "images_evaluees": 3, "mae_libres": 0.5, "erreurs_oubli": 2,
        "propre_images_evaluees": 2, "propre_erreurs_oubli": 1}


def test_the_protocol_file_is_read_without_being_modified():
    pytest.importorskip("yaml")
    path = ROOT / "configs" / "evaluation_protocol.yaml"
    before = path.read_bytes()
    assert analysis.read_protocol(path) == {"conf": 0.25, "nms_iou": 0.7, "imgsz": 640, "matching_iou": 0.5}
    assert path.read_bytes() == before


def test_test_split_evaluation_gives_both_the_full_and_the_clean_figures(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    _, audit, weights, protocol = build_root(tmp_path)
    run_main(monkeypatch, tmp_path, "--weights", weights, "--split", "test", "--protocol", protocol.name,
             "--exclude-mislabelled", audit.name, "--output", "out", "--metrics", "metrics.json",
             "--conf", "0.9", "--device", "cpu")
    summary = json.loads((tmp_path / "out" / "comptage_resume.json").read_text(encoding="utf-8"))
    assert summary["split"] == "test" and summary["complet"] is True
    assert summary["images_evaluees"] == 3
    assert summary["seuil_confiance"] == 0.25  # le protocole l'emporte sur --conf
    assert summary["erreurs_par_type"]["confusion"] == 2  # les deux boites de l'image a labels faux
    clean = summary["sous_ensemble_propre"]
    assert clean["images_evaluees"] == 2 and clean["images_exclues"] == 1
    assert clean["erreurs_par_type"]["confusion"] == 0 and clean["mae_libres"] == 0
    metrics = json.loads((tmp_path / "out" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["images_evaluees"] == 3 and metrics["propre_images_evaluees"] == 2
    assert metrics["erreurs_confusion"] == 2 and metrics["propre_erreurs_confusion"] == 0
    assert len((tmp_path / "out" / "comptage.csv").read_text(encoding="utf-8").splitlines()) == 4


def test_the_default_run_still_reads_only_validation_and_writes_the_same_files(tmp_path, monkeypatch):
    _, _, weights, _ = build_root(tmp_path)
    run_main(monkeypatch, tmp_path, "--weights", weights, "--output", "out", "--device", "cpu")
    summary = json.loads((tmp_path / "out" / "comptage_resume.json").read_text(encoding="utf-8"))
    assert summary["images_evaluees"] == 2  # le lot valid, jamais le lot test
    assert "split" not in summary and "sous_ensemble_propre" not in summary and "complet" not in summary
    assert not (tmp_path / "out" / "metrics.json").exists()
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "comptage.csv", "comptage_resume.json", "erreurs_detail.csv", "evaluation_environment.json"}


def test_a_protocol_with_another_matching_threshold_is_refused(tmp_path, monkeypatch):
    pytest.importorskip("yaml")
    _, _, weights, protocol = build_root(tmp_path)
    protocol.write_text(protocol.read_text(encoding="utf-8").replace("matching_iou: 0.5", "matching_iou: 0.6"),
                        encoding="utf-8")
    with pytest.raises(ValueError, match="appariement"):
        run_main(monkeypatch, tmp_path, "--weights", weights, "--protocol", protocol.name, "--output", "out")


# --- contrat par lot ---------------------------------------------------------------------------------

def contract_files(tmp_path, split="test", names=None):
    pytest.importorskip("yaml")
    manifest, _, _, _ = build_root(tmp_path)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    protocol = tmp_path / "protocol_split.yaml"
    count = len([i for i in IMAGES if i[2] == split])
    protocol.write_text(f"split: {split}\nmanifest_sha256: {digest}\nimages: {count}\nconfidence: 0.25\n"
                        "nms_iou: 0.7\nmatching_iou: 0.5\nimgsz: 640\n", encoding="utf-8")
    counting = tmp_path / "counting.csv"
    names = names if names is not None else [i[0] for i in IMAGES if i[2] == split]
    counting.write_text("image\n" + "\n".join(names) + "\n", encoding="utf-8")
    summary = {"seuil_confiance": 0.25, "seuil_nms_iou": 0.7, "seuil_appariement_iou": 0.5, "imgsz": 640}
    return manifest, protocol, counting, summary, digest


def test_the_contract_is_unchanged_by_default_and_requires_the_test_evaluated_tag(tmp_path):
    manifest, protocol, counting, summary, digest = contract_files(tmp_path, "valid")
    tags = {"type": "training", "test_evaluated": "false", "manifest_sha256": digest}
    assert contract.verify_contract({"tags": tags}, summary, counting, manifest, protocol)["complete_validation_set"]
    tags["test_evaluated"] = "true"
    with pytest.raises(ValueError, match="test_evaluated=false"):
        contract.verify_contract({"tags": tags}, summary, counting, manifest, protocol)


def test_the_contract_can_check_the_test_split_explicitly(tmp_path):
    manifest, protocol, counting, summary, digest = contract_files(tmp_path, "test")
    metadata = {"tags": {"type": "training", "test_evaluated": "true", "manifest_sha256": digest}}
    summary["split"] = "test"
    report = contract.verify_contract(metadata, summary, counting, manifest, protocol, expected_split="test")
    assert report["protocol_matches"] is True
    with pytest.raises(ValueError, match="Invalid evaluation protocol"):  # par defaut : protocole valid attendu
        contract.verify_contract(metadata, summary, counting, manifest, protocol)


def test_the_test_contract_rejects_a_wrong_split_an_incomplete_run_and_unknown_splits(tmp_path):
    manifest, protocol, counting, summary, digest = contract_files(tmp_path, "test")
    metadata = {"tags": {"type": "training", "manifest_sha256": digest}}
    with pytest.raises(ValueError, match="Partial or non-validation"):
        contract.verify_contract(metadata, {**summary, "split": "valid"}, counting, manifest, protocol,
                                 expected_split="test")
    counting.write_text("image\n2012-10-13_10_00_00.jpg\n", encoding="utf-8")
    with pytest.raises(ValueError, match="complete validation split"):
        contract.verify_contract(metadata, {**summary, "split": "test"}, counting, manifest, protocol,
                                 expected_split="test")
    with pytest.raises(ValueError, match="Unsupported split"):
        contract.verify_contract(metadata, summary, counting, manifest, protocol, expected_split="train")


# --- export du champion et du meilleur checkpoint ------------------------------------------------------

fetch = load_script("parkvision_fetch_champion", "src/models/fetch_champion.py")


def test_the_champion_version_is_pinned_in_params_yaml():
    assert fetch.load_params(ROOT / "params.yaml") == {"model_name": "ParkVision-Detector", "version": 2}


def test_champion_params_have_defaults_and_are_validated(tmp_path):
    assert fetch.load_params(tmp_path / "absent.yaml") == fetch.DEFAULTS
    path = tmp_path / "params.yaml"
    path.write_text("fetch_champion:\n  version: 5\n", encoding="utf-8")
    assert fetch.load_params(path) == {"model_name": "ParkVision-Detector", "version": 5}
    for text, message in (("fetch_champion:\n  version: 0\n", "entier positif"),
                          ("fetch_champion:\n  version: two\n", "entier positif"),
                          ("fetch_champion:\n  alias: champion\n", "inconnu")):
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            fetch.load_params(path)


def test_the_exported_checkpoint_is_verified_then_copied_atomically(tmp_path):
    source = tmp_path / "best.pt"
    source.write_bytes(b"checkpoint-bytes")
    digest = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    destination = tmp_path / "models" / "champion.pt"
    assert fetch.export_checkpoint(source, destination, digest) == digest
    assert destination.read_bytes() == b"checkpoint-bytes"
    assert [p.name for p in destination.parent.iterdir()] == ["champion.pt"]  # pas de fichier temporaire
    other = tmp_path / "models" / "other.pt"
    with pytest.raises(ValueError, match="empreinte"):
        fetch.export_checkpoint(source, other, "0" * 64)
    assert not other.exists()


def test_training_can_export_its_best_checkpoint_to_a_fixed_path(tmp_path):
    train = load_script("parkvision_train_export", "src/models/train.py")
    best = tmp_path / "runs" / "weights" / "best.pt"
    best.parent.mkdir(parents=True)
    best.write_bytes(b"best")
    digest = train.export_best_checkpoint(best, tmp_path / "models" / "champion.pt")
    assert digest == hashlib.sha256(b"best").hexdigest()
    assert (tmp_path / "models" / "champion.pt").read_bytes() == b"best"
    with pytest.raises(FileNotFoundError):
        train.export_best_checkpoint(tmp_path / "absent.pt", tmp_path / "models" / "x.pt")


# --- declaration DVC -----------------------------------------------------------------------------------

def test_the_dvc_chain_runs_from_data_preparation_to_evaluation():
    yaml = pytest.importorskip("yaml")
    stages = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    assert list(stages) == ["prepare_split", "prepare_yolo", "train", "evaluate"]
    train, evaluate = stages["train"], stages["evaluate"]
    assert train["frozen"] is True  # externe : tourne sur Colab, jamais relancee en local
    assert "src/models/train.py --config configs/train_b.yaml" in train["cmd"]
    assert "data/processed/yolo" in train["deps"] and "models/champion.pt" in train["outs"]
    assert "models/champion.pt" in evaluate["deps"]  # lien train -> evaluate
    assert "configs/evaluation_protocol.yaml" in evaluate["deps"]
    assert "--split test" in " ".join(evaluate["cmd"].split()) and "--protocol configs/evaluation_protocol.yaml" in evaluate["cmd"]
    assert "reports/evaluation_test/metrics.json" in [next(iter(m)) for m in evaluate["metrics"]]
    assert all(next(iter(out.values()))["cache"] is False for out in evaluate["outs"])  # les rapports restent dans Git
    assert "GPU" in train["desc"] and "Colab" in train["desc"]


def test_the_published_validation_report_is_not_an_output_of_the_stage():
    yaml = pytest.importorskip("yaml")
    evaluate = yaml.safe_load((ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]["evaluate"]
    outputs = [next(iter(out)) for out in evaluate["outs"]] + [next(iter(m)) for m in evaluate["metrics"]]
    assert outputs and all(path.startswith("reports/evaluation_test/") for path in outputs)
