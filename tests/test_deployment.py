"""Déploiement continu vers la recette : la vérification du service déployé, le job de la CI et la promotion."""
import importlib.util
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
PROMOTE = ROOT / ".github" / "workflows" / "promote.yml"

spec = importlib.util.spec_from_file_location("check_deployment", ROOT / "scripts" / "check_deployment.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


@pytest.fixture
def service():
    """Petit serveur local dont on choisit les réponses de /health et /ready."""
    answers = {"/health": (200, {"status": "ok"}), "/ready": (200, {"status": "ready"})}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = answers.get(self.path, (404, {}))
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", answers
    server.shutdown()


# --- la vérification ---------------------------------------------------------------------------------------


def test_a_service_with_a_loaded_champion_passes(service):
    url, _ = service
    assert check.main(["--url", url, "--timeout", "5", "--require-ready"]) == 0


def test_a_service_without_registry_credentials_passes_unless_ready_is_required(service):
    url, answers = service
    answers["/ready"] = (503, {"detail": {"code": "model_unavailable", "message": "Model is unavailable"}})
    assert check.main(["--url", url, "--timeout", "5"]) == 0
    assert check.main(["--url", url, "--timeout", "5", "--require-ready"]) == 1


def test_another_error_on_ready_fails_even_without_credentials(service):
    url, answers = service
    answers["/ready"] = (500, {})
    assert check.main(["--url", url, "--timeout", "5"]) == 1


def test_a_service_that_is_unhealthy_fails_after_the_timeout(service):
    url, answers = service
    answers["/health"] = (503, {"status": "starting"})
    assert check.main(["--url", url, "--timeout", "1"]) == 1


def test_a_service_that_does_not_answer_fails(capsys):
    assert check.main(["--url", "http://127.0.0.1:9", "--timeout", "1"]) == 1
    assert "injoignable" in capsys.readouterr().out


# --- le job de la CI -----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def deploy():
    return yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]["deploy-staging"]


def test_the_staging_deployment_follows_the_publication_and_only_runs_from_main(deploy):
    assert deploy["needs"] == ["publish-image"]
    assert "github.event_name == 'push'" in deploy["if"] and "refs/heads/main" in deploy["if"]


def test_it_pulls_the_published_image_by_commit_tag_instead_of_rebuilding(deploy):
    runs = "\n".join(step.get("run", "") for step in deploy["steps"])
    assert 'docker pull "$IMAGE:$TAG"' in runs
    assert "TAG=sha-${GITHUB_SHA::7}" in runs  # the short sha tag that docker/metadata-action wrote
    assert "docker build " not in runs and not any("build-push-action" in str(s.get("uses", "")) for s in deploy["steps"])


def test_the_container_gets_no_secret_and_is_only_reachable_from_the_runner(deploy):
    run = next(step["run"] for step in deploy["steps"] if "docker run" in step.get("run", ""))
    assert "-p 127.0.0.1:8000:8000" in run and "--env-file" not in run and "secrets." not in run


def test_the_staging_tag_is_only_given_after_the_check_and_the_container_is_always_removed(deploy):
    names = [step.get("name", "") for step in deploy["steps"]]
    assert names.index("Check the deployed service") < names.index("Mark this image as the staging one")
    last = deploy["steps"][-1]
    assert last["if"] == "always()" and "docker rm -f staging" in last["run"]


def test_the_job_can_write_packages_and_nothing_else(deploy):
    assert deploy["permissions"] == {"contents": "read", "packages": "write"}


# --- la promotion --------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def promote():
    return yaml.safe_load(PROMOTE.read_text(encoding="utf-8"))


def test_the_promotion_is_manual_and_goes_through_the_production_environment(promote):
    triggers = promote.get("on") or promote.get(True)
    assert set(triggers) == {"workflow_dispatch"}
    assert promote["jobs"]["promote"]["environment"] == "production"
    assert promote["permissions"] == {"contents": "read"}
    assert promote["jobs"]["promote"]["permissions"] == {"contents": "read", "packages": "write"}


def test_it_only_promotes_the_image_that_is_in_staging_and_does_not_rebuild_it(promote):
    steps = promote["jobs"]["promote"]["steps"]
    run = next(step for step in steps if "imagetools create" in step.get("run", ""))
    assert run["env"] == {"TAG": "${{ inputs.tag }}"}
    assert "${{" not in run["run"]  # the input goes through the environment, never into the script text
    assert '"$staging" != "$wanted"' in run["run"] and "exit 1" in run["run"]
    assert 'imagetools create --tag "$IMAGE:production" "$IMAGE:$TAG"' in run["run"]
    assert not any("build-push-action" in str(step.get("uses", "")) for step in steps)


def test_the_tag_input_is_validated_before_use(promote):
    run = next(step["run"] for step in promote["jobs"]["promote"]["steps"] if "imagetools create" in step.get("run", ""))
    assert re.search(r"case \"\$TAG\" in sha-\[0-9a-f\]\*\)", run)


def test_the_new_workflows_use_only_the_token_github_gives_and_pinned_actions():
    for path in (CI, PROMOTE):
        text = path.read_text(encoding="utf-8")
        assert set(re.findall(r"secrets\.(\w+)", text)) <= {"GITHUB_TOKEN"}
        for ref in re.findall(r"uses: ([\w./-]+@\S+)", text):
            assert re.fullmatch(r"[\w./-]+@v\d+(\.\d+)*", ref), ref
