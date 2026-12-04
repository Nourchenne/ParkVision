"""Dockerfile.training : environnement d'entraînement reproductible, sûr par défaut, construit par la CI."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / "Dockerfile.training"


@pytest.fixture(scope="module")
def text():
    return DOCKERFILE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def instructions(text):
    """Les instructions Docker, sans commentaires, avec les lignes continuées par un antislash recollées."""
    joined = re.sub(r"\\\n\s*", " ", text)
    return [line.strip() for line in joined.splitlines() if line.strip() and not line.strip().startswith("#")]


def starting_with(instructions, keyword):
    return [line for line in instructions if line.split(None, 1)[0].upper() == keyword]


def test_it_is_a_separate_multi_stage_file_from_the_inference_image(instructions):
    assert (ROOT / "Dockerfile.backend").is_file()  # l'image d'inférence reste distincte
    stages = starting_with(instructions, "FROM")
    assert len(stages) == 2 and stages[0].endswith("AS builder")
    assert all("python:3.12-slim" in stage for stage in stages)  # la version de Python de l'environnement d'entraînement
    assert starting_with(instructions, "COPY")[1].startswith("COPY --from=builder /opt/venv /opt/venv")


def test_it_installs_the_pinned_training_requirements(instructions):
    assert (ROOT / "requirements-training.txt").is_file()
    assert any("COPY requirements-training.txt" in line for line in instructions)
    assert any("pip install" in line and "-r requirements-training.txt" in line for line in instructions)
    # les dépendances de service ne sont pas celles de l'entraînement
    assert not any("requirements-serving.txt" in line for line in instructions)


def test_torch_comes_from_a_configurable_index_with_pinned_versions(instructions):
    args = dict(line.split(None, 1)[1].split("=", 1) for line in starting_with(instructions, "ARG") if "=" in line)
    assert args["TORCH_INDEX_URL"].endswith("/whl/cpu")  # CPU par défaut ; le GPU se choisit à la construction
    assert re.fullmatch(r"\d+\.\d+\.\d+", args["TORCH_VERSION"]) and re.fullmatch(r"\d+\.\d+\.\d+", args["TORCHVISION_VERSION"])
    installs = [line for line in instructions if "pip install" in line]
    assert any("torch==${TORCH_VERSION}" in line and "${TORCH_INDEX_URL}" in line for line in installs)
    assert any("torchvision==${TORCHVISION_VERSION}" in line and "--no-deps" in line for line in installs)


def test_the_pinned_torch_versions_are_the_ones_the_project_runs_with():
    # torchvision 0.29 est construit pour torch 2.15 : le couple épinglé ne doit pas dériver seul
    text = DOCKERFILE.read_text(encoding="utf-8")
    assert "ARG TORCH_VERSION=2.15.0" in text and "ARG TORCHVISION_VERSION=0.29.2" in text
    assert "torchvision==0.29.2" in (ROOT / "Dockerfile.backend").read_text(encoding="utf-8")


def test_it_runs_the_training_script_and_is_safe_by_default(instructions):
    entrypoint = starting_with(instructions, "ENTRYPOINT")
    assert entrypoint == ['ENTRYPOINT ["python", "src/models/train.py"]']
    assert (ROOT / "src" / "models" / "train.py").is_file()
    command = starting_with(instructions, "CMD")
    assert command == ['CMD ["--config", "configs/train_b.yaml", "--check"]']  # vérifie, n'entraîne jamais par accident
    assert (ROOT / "configs" / "train_b.yaml").is_file()


def test_it_does_not_run_as_root_and_owns_the_writable_folders(instructions):
    assert starting_with(instructions, "USER") == ["USER trainer"]
    creation = next(line for line in instructions if "useradd" in line)
    assert "--uid 1000" in creation
    for folder in ("/app/runs", "/app/tracking", "/app/exports", "/app/models"):
        assert folder in creation  # les dossiers que le script écrit existent et appartiennent à l'utilisateur


def test_the_image_holds_code_and_configuration_only_not_data_or_secrets(instructions):
    copies = [line for line in starting_with(instructions, "COPY") if "--from" not in line][1:]
    sources = {line.split()[-2] for line in copies}
    assert sources == {"src/", "configs/", "params.yaml"}
    assert not any(".env" in line or "data" in line.split() for line in copies)
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    for entry in (".env", ".git", "data", "runs", "tracking", "models", "*.pt", "*.onnx", "mlruns"):
        assert entry in ignored, entry  # le contexte de construction ne transporte ni données, ni poids, ni secrets


def test_the_documented_usage_matches_the_file(text):
    assert "docker build -f Dockerfile.training" in text
    assert "--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121" in text
    assert "--gpus all" in text and "--export-best models/champion.pt" in text


def test_the_ci_builds_it_and_runs_smoke_tests():
    yaml = pytest.importorskip("yaml")
    workflow = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["docker-training"]
    commands = [step["run"] for step in job["steps"] if "run" in step]
    assert any("docker build" in cmd and "-f Dockerfile.training" in cmd for cmd in commands)
    assert any("--entrypoint python" in cmd and "import torch" in cmd and "ultralytics" in cmd for cmd in commands)
    assert any(cmd.endswith("--help") for cmd in commands)  # le point d'entrée démarre
    assert any('id parkvision-training:ci -u)" = "1000"' in cmd for cmd in commands)  # et ne tourne pas en root
    assert "publish-image" not in job.get("needs", [])  # l'image d'entraînement n'est pas publiée


def test_the_readme_and_the_workflow_doc_explain_how_to_use_it():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    doc = (ROOT / "docs" / "training_workflow.md").read_text(encoding="utf-8")
    assert "Dockerfile.training" in readme
    for needle in ("Dockerfile.training", "--gpus all", "-v ./data:/app/data", "--check"):
        assert needle in doc
