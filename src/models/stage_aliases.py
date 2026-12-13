"""Show the registry status of the champion as `production` and mark a `staging` candidate.

MLflow 3 replaces the old model stages (Staging, Production) with aliases. The service loads the
`champion` alias; this script adds the two status names used in the course, without moving `champion`:

    python -m src.models.stage_aliases                  # production = current champion
    python -m src.models.stage_aliases --staging 3      # and staging = version 3

Only the `production` and `staging` aliases are written. No model is registered, promoted or deleted.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.registry import ENDPOINT, MODEL, exit_on_mlflow_error, expected_alias

PRODUCTION = "production"
STAGING = "staging"


def sync_aliases(client, staging: str | None = None) -> dict:
    """Point `production` at the champion and, if given, `staging` at another existing version."""
    champion = expected_alias(client)
    if champion is None:
        raise ValueError("no champion alias: promote a model before setting the production alias")
    targets = {PRODUCTION: champion}
    if staging is not None:
        staging = str(staging)
        if staging == champion:
            raise ValueError("the staging version must differ from the champion")
        client.get_model_version(MODEL, staging)  # fails if the version does not exist
        targets[STAGING] = staging
    for alias, version in targets.items():
        client.set_registered_model_alias(MODEL, alias, version)
    for alias, version in targets.items():
        observed = str(client.get_model_version_by_alias(MODEL, alias).version)
        if observed != version:
            raise RuntimeError(f"{alias} alias readback mismatch: expected {version}, found {observed}")
    return {"champion": champion, **targets}


def main(argv=None) -> None:
    from dotenv import load_dotenv
    from mlflow import MlflowClient

    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracking-uri", default=ENDPOINT)
    parser.add_argument("--staging", help="registered version to mark as the staging candidate")
    args = parser.parse_args(argv)
    client = MlflowClient(tracking_uri=args.tracking_uri, registry_uri=args.tracking_uri)
    print(json.dumps(sync_aliases(client, args.staging), indent=2))


if __name__ == "__main__":
    from mlflow.exceptions import MlflowException

    try:
        main()
    except MlflowException as error:
        exit_on_mlflow_error(error)
