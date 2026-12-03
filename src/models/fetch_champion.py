"""Exporte le checkpoint d'une version du registre MLflow vers models/champion.pt.

Le modele est entraine sur GPU hors de cette machine (etape `train` de dvc.yaml), puis enregistre
dans le Model Registry. Ce script en rapatrie le checkpoint (le `best.pt` du paquet enregistre) pour
que l'etape `evaluate` puisse tourner en local. Lecture seule : aucune ecriture dans le registre, et
la version est figee dans params.yaml (section fetch_champion), pas l'alias `champion`, qui peut bouger.

    python src/models/fetch_champion.py

Il faut les identifiants DagsHub du fichier .env. Le paquet est verifie (empreinte du checkpoint comparee
a celle du registre) et reutilise depuis le cache local s'il y est deja.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src" / "data"))

from split_params import parse_params

PARAMS_FILE = ROOT / "params.yaml"
SECTION = "fetch_champion"
DEFAULTS = {"model_name": "ParkVision-Detector", "version": 2}
DESTINATION = ROOT / "models" / "champion.pt"


def load_params(path: Path = PARAMS_FILE) -> dict:
    values = dict(DEFAULTS)
    if path.is_file():
        section = parse_params(path.read_text(encoding="utf-8")).get(SECTION) or {}
        unknown = set(section) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"params.yaml : parametre(s) inconnu(s) dans {SECTION} : {sorted(unknown)}")
        values.update(section)
    if not isinstance(values["model_name"], str) or not values["model_name"]:
        raise ValueError("params.yaml : model_name doit etre un texte non vide")
    if isinstance(values["version"], bool) or not isinstance(values["version"], int) or values["version"] < 1:
        raise ValueError("params.yaml : version doit etre un entier positif")
    return values


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_in_package(package: Path) -> Path:
    """Chemin du checkpoint decrit par le MLmodel du paquet (sans symlink, sans sortie du paquet)."""
    from src.api import model_cache

    flavor = (model_cache._load_mlmodel(package).flavors or {}).get("python_function") or {}
    artifacts = flavor.get("artifacts") or {}
    relative = (artifacts.get("checkpoint") or {}).get("path")
    if not isinstance(relative, str):
        raise ValueError("Le paquet ne decrit pas de checkpoint.")  # noqa: TRY004
    return model_cache._safe_file(package, relative)


def export_checkpoint(source: Path, destination: Path, expected_sha256: str) -> str:
    """Copie le checkpoint apres verification de son empreinte ; renvoie cette empreinte."""
    actual = sha256(source)
    if actual != expected_sha256:
        raise ValueError("L'empreinte du checkpoint ne correspond pas a celle du registre.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, suffix=".tmp")
    os.close(descriptor)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return actual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DESTINATION)
    args = parser.parse_args()

    from mlflow import MlflowClient

    from src.api import model_cache
    from src.api.config import get_settings
    from src.api.model_service import _obtain_package

    params = load_params()
    settings = get_settings()
    client = MlflowClient(tracking_uri=settings.tracking_uri, registry_uri=settings.tracking_uri)
    version = client.get_model_version(params["model_name"], str(params["version"]))
    identity = model_cache.identity_from_version(params["model_name"], version)
    if identity is None:
        raise SystemExit("La version n'a pas de provenance verifiee (empreinte du checkpoint absente).")
    uri = f"models:/{params['model_name']}/{params['version']}"
    package = _obtain_package(settings, version, identity, uri, None)
    digest = export_checkpoint(checkpoint_in_package(package), args.output, identity.checkpoint_sha256)
    print(f"{params['model_name']} version {params['version']} (run {identity.run_id}) -> {args.output}")
    print(f"sha256 du checkpoint : {digest}")


if __name__ == "__main__":
    main()
