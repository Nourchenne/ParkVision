"""Vérifie qu'une instance du service qui vient d'être déployée répond comme prévu.

    python scripts/check_deployment.py --url http://127.0.0.1:8000 [--timeout 90] [--require-ready]

Utilisé par le job `deploy-staging` de la CI : l'image qui vient d'être publiée est tirée du registre, lancée,
puis ce script attend qu'elle réponde. Sans identifiants du Model Registry (aucun secret n'est donné à ce job),
le service démarre mais ne peut pas charger le champion : `/health` répond 200 et `/ready` répond 503
`model_unavailable`. C'est le comportement attendu, et il est accepté. Avec `--require-ready`, `/ready` doit au
contraire répondre 200 (champion chargé), pour une instance qui a ses identifiants.

Code de sortie : 0 si le service est conforme, 1 sinon. Aucune dépendance en dehors de la bibliothèque standard.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def fetch(url: str) -> tuple[int, dict]:
    """Retourne (code HTTP, corps JSON) ; un corps illisible donne un dictionnaire vide."""
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        body = json.loads(raw)
    except ValueError:
        body = {}
    return status, body if isinstance(body, dict) else {}


def wait_for_health(base_url: str, timeout: float, interval: float = 2.0) -> tuple[bool, str]:
    """Attend que /health réponde 200 avec `status: ok` ; retourne (réussi, dernier constat)."""
    deadline = time.monotonic() + timeout
    last = "aucune réponse"
    while True:
        try:
            status, body = fetch(f"{base_url}/health")
            last = f"/health : HTTP {status}, status={body.get('status')!r}"
            if status == 200 and body.get("status") == "ok":
                return True, last
        except (urllib.error.URLError, OSError) as error:
            last = f"/health injoignable ({error})"
        if time.monotonic() >= deadline:
            return False, last
        time.sleep(interval)


def check_ready(base_url: str, require_ready: bool) -> tuple[bool, str]:
    """/ready : 200 si le champion est chargé ; 503 `model_unavailable` accepté sans identifiants."""
    status, body = fetch(f"{base_url}/ready")
    if status == 200:
        return True, "/ready : HTTP 200, le champion est chargé"
    code = (body.get("detail") or {}).get("code") if isinstance(body.get("detail"), dict) else None
    if status == 503 and code == "model_unavailable" and not require_ready:
        return True, "/ready : HTTP 503 model_unavailable (attendu sans identifiants du registre)"
    return False, f"/ready : HTTP {status}, code={code!r}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=90.0, help="secondes d'attente de /health")
    parser.add_argument("--require-ready", action="store_true", help="exige que le champion soit chargé")
    args = parser.parse_args(argv)
    base_url = args.url.rstrip("/")

    healthy, message = wait_for_health(base_url, args.timeout)
    print(message)
    if not healthy:
        return 1
    ready, message = check_ready(base_url, args.require_ready)
    print(message)
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(main())
