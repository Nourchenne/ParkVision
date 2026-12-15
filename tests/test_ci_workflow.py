"""Image publication in the CI workflow: only from main, only when green, least privilege."""
import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


@pytest.fixture(scope="module")
def workflow():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def publish(workflow):
    return workflow["jobs"]["publish-image"]


def steps_using(job, prefix):
    return [step for step in job["steps"] if str(step.get("uses", "")).startswith(prefix)]


def test_the_image_is_published_only_from_a_push_to_main(workflow, publish):
    condition = publish["if"]
    assert "github.event_name == 'push'" in condition and "refs/heads/main" in condition
    triggers = workflow.get("on") or workflow.get(True)  # PyYAML reads the key `on` as a boolean
    assert set(triggers) == {"pull_request", "push"}
    assert triggers["push"]["branches"] == ["main"]
    assert "pull_request" not in condition  # a pull request can never reach this job


def test_it_waits_for_every_other_job_to_pass(workflow, publish):
    others = set(workflow["jobs"]) - {"publish-image", "deploy-staging"}  # the staging deployment follows publication
    assert set(publish["needs"]) == others == {"quality", "frontend", "docker-security", "docker-training"}


def test_it_has_the_least_privilege_needed_to_push_a_package(workflow, publish):
    assert publish["permissions"] == {"contents": "read", "packages": "write"}
    assert "permissions" not in workflow  # nothing else is widened for the other jobs
    for name, job in workflow["jobs"].items():
        if name not in {"publish-image", "deploy-staging"}:  # the second one is covered by test_deployment.py
            assert "packages" not in job.get("permissions", {})


def test_it_logs_in_to_ghcr_with_the_builtin_token_and_no_other_secret():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert set(re.findall(r"secrets\.(\w+)", text)) == {"GITHUB_TOKEN"}  # nothing to create or to leak
    login = steps_using(yaml.safe_load(text)["jobs"]["publish-image"], "docker/login-action")[0]["with"]
    assert login == {"registry": "ghcr.io", "username": "${{ github.actor }}",
                     "password": "${{ secrets.GITHUB_TOKEN }}"}


def test_the_image_name_is_lower_case_and_tagged_latest_and_by_commit(publish):
    name_step = next(step for step in publish["steps"] if "IMAGE=" in step.get("run", ""))
    assert "${GITHUB_REPOSITORY,,}" in name_step["run"] and name_step["run"].endswith('"$GITHUB_ENV"')
    meta = steps_using(publish, "docker/metadata-action")[0]["with"]
    assert meta["images"] == "${{ env.IMAGE }}"
    assert "type=raw,value=latest" in meta["tags"] and "type=sha" in meta["tags"]


def test_it_builds_the_backend_dockerfile_and_pushes_with_the_generated_tags(publish):
    build = steps_using(publish, "docker/build-push-action")[0]["with"]
    assert build["file"] == "Dockerfile.backend" and build["context"] == "." and build["push"] is True
    assert build["tags"] == "${{ steps.meta.outputs.tags }}"
    assert build["labels"] == "${{ steps.meta.outputs.labels }}"  # carries the repository link of the package


def test_every_action_is_pinned_to_a_version_tag(workflow):
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            if "uses" in step:
                assert re.fullmatch(r"[\w./-]+@v\d+(\.\d+)*", step["uses"]), step["uses"]


def test_the_readme_gives_the_pull_and_run_commands_for_that_image():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    image = "ghcr.io/nourchenne/parkvision-backend"
    assert f"docker pull {image}:latest" in readme
    assert re.search(rf"docker run .*{re.escape(image)}:latest", readme)
    assert "PARKVISION_DOCKER_BRIDGE_TRUSTED=true" in readme and "127.0.0.1:8000:8000" in readme
