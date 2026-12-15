# ParkVision

ParkVision detects parking spaces and classifies them as `space-empty` or
`space-occupied`. The number of detections in each class provides a per-image
parking count. The repository contains YOLO training and validation tools,
day-separated PKLot data preparation with DVC, MLflow run exports, and a
lightweight model-quality gate.

Registry packaging, policy-based champion selection, and rollback are covered
in [the Phase 2 workflow](docs/mlops_phase2.md). Automatic promotion is disabled
by default and requires explicit policy values and a shared writer lock.

The MLOps requirements that this project deliberately does not cover (continuous deployment to a hosted
target, separate dev/staging/prod environments, cross-validation) and the partial ones (continuous training
decides but does not train) are listed with what replaces each of them in
[docs/limites_mlops.md](docs/limites_mlops.md).

## Démarrage rapide (une commande)

Application complète, API FastAPI et interface React :

```powershell
copy .env.example .env    # puis renseigner MLFLOW_TRACKING_USERNAME et MLFLOW_TRACKING_PASSWORD (DagsHub)
docker compose up --build
```

- Interface : http://127.0.0.1:5173
- API et documentation Swagger : http://127.0.0.1:8000/docs
- Avec la surveillance : `docker compose --profile monitoring up --build` (Prometheus sur
  http://127.0.0.1:9090, Grafana sur http://127.0.0.1:3000).

Pipeline de données et évaluation finale depuis un clone neuf, en une commande :
`python scripts/pipeline.py` (ou `make all`). Le script enchaîne `dvc pull`, la récupération du champion
depuis le registre, `dvc repro` et `dvc metrics show`.

## Architecture

![Architecture de ParkVision](docs/architecture.png)

Le détail de chaque composant et des flux est dans [docs/architecture.md](docs/architecture.md) ; le schéma
se régénère depuis le texte Mermaid [docs/architecture.mmd](docs/architecture.mmd).

## Model serving and video MVP — Phase 3

Local, read-only serving of the registered `champion` with a verified persistent
model cache. The API resolves the alias to an exact version at startup, performs
no registry writes, and reuses a verified cached package instead of repeatedly
downloading artifacts. See the [serving guide](docs/mlops_phase3_fastapi.md) for
configuration, verification, recovery, security limits, and Docker plans, and
the [video guide](docs/mlops_phase3_video_mvp.md) for MP4/YouTube sessions and
the React application.

```powershell
# From the repository root; use this checkout's venv explicitly
.\venv\Scripts\python.exe -m pip install -r requirements-serving.txt
.\venv\Scripts\python.exe -m uvicorn src.api.main:app `
  --host 127.0.0.1 --port 8000 --workers 1
```

Copy `.env.example` to the ignored `.env` and use your own DagsHub username and
access token there. In a second terminal, run the React frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173/`. Vite proxies REST, WebSocket, source playback,
and preview requests to FastAPI on `127.0.0.1:8000`. Endpoints include `/health`,
`/ready`, `/model-info`, `/predict`, `/video/upload`, and `/video/youtube`. The local reload endpoint
`/internal/model/reload` is opt-in via `PARKVISION_MODEL_RELOAD_ENABLED=true`
and always requires loopback access. The verified cache defaults to
`~/.parkvision/model-cache` and can be moved with `PARKVISION_MODEL_CACHE_DIR`
(for a future Docker volume).

Overlays are sampled per-frame estimates with a timestamped preview fallback;
they are not persistent parking-slot IDs or vehicle tracking.

### ONNX export of the champion

`python -m src.models.export_onnx` exports the champion checkpoint to ONNX and benchmarks ONNX Runtime
against PyTorch (the network alone runs about 1.3 to 1.4 times faster on CPU; end to end through
ultralytics the difference depends on the exported input size). The exported model, the measurements and
the comparison of the detections are in [docs/onnx.md](docs/onnx.md) and `reports/onnx/`. The API still
serves the PyTorch champion from the registry.

### Docker image (GitHub Container Registry)

Every green push to `main` publishes the backend image to `ghcr.io`, tagged `latest` and with the commit
(`sha-<7 characters>`). Pull requests never publish. To fetch and run it (the model is downloaded from the
registry with your own DagsHub credentials in `.env`, then cached in the container):

```powershell
docker pull ghcr.io/nourchenne/parkvision-backend:latest
docker run --rm -p 127.0.0.1:8000:8000 --env-file .env -e PARKVISION_DOCKER_BRIDGE_TRUSTED=true ghcr.io/nourchenne/parkvision-backend:latest
```

The API is then on `http://127.0.0.1:8000` (the port is bound to the loopback address only; the flag
`PARKVISION_DOCKER_BRIDGE_TRUSTED=true` is needed because Docker rewrites the source address of the
requests). For the whole application with the frontend, use `docker compose up --build`. If the package is
private, sign in first with `docker login ghcr.io` and a token that can read packages; a maintainer can make
it public in the package settings on GitHub.

After the publication, the `deploy-staging` job of the CI pulls that image back by its commit tag, starts it and
checks it with `scripts/check_deployment.py` (`/health` must answer 200; without registry credentials `/ready`
answers 503 `model_unavailable`, which is expected). Only then is the image also tagged `staging`. The manual
workflow *Actions → Promote an image to production* gives the `production` tag to the image that is currently in
staging (the same image, nothing is rebuilt), behind the `production` GitHub environment where a maintainer can
require an approval. There is still no server to run it on: see [docs/limites_mlops.md](docs/limites_mlops.md).

## Model Registry — Phase 2

The [teammate registration guide](docs/model_registry_teammate_guide.md) walks
through read-only import inspection, validation evidence, candidate preparation,
and explicit registration in the [ParkVision DagsHub Model Registry](https://dagshub.com/Nourchenne/ParkVision.mlflow).
Registry state verified on 2026-11-20:
- Version 2: YOLOv8s (B), selected as the initial `champion`.
- Version 3: YOLO26n (C), with a new verified evaluation.
- Version 1: historical YOLO26n evaluation, preserved unchanged.

Use `models:/ParkVision-Detector@champion` to resolve the selected model.

Statuts du registre : MLflow 3 remplace les anciens stages (Staging, Production) par des alias. L'alias
`production` suit le champion servi et l'alias `staging` désigne le candidat en attente (la version 3,
YOLO26n) ; `champion` reste l'alias chargé par l'API. Pour les mettre à jour, sans jamais déplacer
`champion` :

```powershell
python -m src.models.stage_aliases --staging 3
```
B and C have verified inference and archived validation evidence.
A remains an MLflow baseline because its counting MAEs exceed the quality thresholds.
The initial champion was selected manually with an MLflow audit record.
Automatic promotion remains disabled; no application deployment has been performed.
Coordinate a single registry writer until all machines share a verified lock strategy.

The recorded Experiment C results are **validation** results. The held-out test
split is reserved for final evaluation after model selection.

## Requirements

Run commands from the repository root. For the quality gate and its tests,
install only PyYAML (CI tests Python 3.10 and 3.12):

```powershell
python -m pip install PyYAML==6.0.3
```

For lint checks, also install `ruff==0.17.3`. Training and inference require
the heavier dependencies in `requirements-training.txt`, a compatible PyTorch
runtime, and locally available data and model weights. They are not needed for
the quality-gate tests. See [the training workflow](docs/training_workflow.md)
for setup, GPU, and MLflow export details.

## Data and training

`dvc.yaml` defines `prepare_split` and `prepare_yolo`. These stages need the
PKLot data in `data/raw`; a fresh checkout does not contain the dataset. After
obtaining the data through the project's DVC workflow, run:

```powershell
dvc repro
python src/models/train.py --config configs/train_c.yaml --check
```

`--check` validates inputs without training. The training environment is also available as a Docker image
(`Dockerfile.training`, CPU or GPU, pinned dependencies, no root; build and run commands in
[the training workflow](docs/training_workflow.md#7-environnement-dentraînement-dans-docker)). For training and run transfer,
follow [the training workflow](docs/training_workflow.md). Experiment reports
are available for [B](docs/experience_b.md) and [C](docs/experience_c.md).

The exploratory data analysis (class balance, places per camera, occupation per day, hours, brightness, box sizes)
is the notebook [notebooks/ParkVision_EDA.ipynb](notebooks/ParkVision_EDA.ipynb); it only reads the data and the
audit files, after `dvc pull`.

Drift on the prediction logs can be checked with an Evidently report
([docs/derive_evidently.md](docs/derive_evidently.md), optional `requirements-monitoring.txt`). Prometheus metrics, alert
rules and a Grafana dashboard are described in [docs/monitoring_prometheus.md](docs/monitoring_prometheus.md)
(`docker compose --profile monitoring up --build`). A minimal continuous-training check (retrain or not, candidate
eligibility; it never trains nor promotes) is described in [docs/entrainement_continu.md](docs/entrainement_continu.md).

## Model-quality validation

The gate reads existing counting results and a portable MLflow export ZIP (or
its `metadata.json`). It uses the recorded best-checkpoint mAP50-95, recomputes
counting errors from `comptage.csv`, and evaluates the **provisional** thresholds
in [model_quality.yaml](configs/model_quality.yaml). It performs no training or
inference. An approved quality check is not deployment approval.

Validate an existing Experiment C export, if the local ZIP is available:

```powershell
python src/analysis/validate_model.py `
  --config configs/model_quality.yaml `
  --counting-csv reports/experience_c/validation/comptage.csv `
  --counting-summary reports/experience_c/validation/comptage_resume.json `
  --detection-metrics exports/C_yolo26n_a43e67dc22424bb6842532de9ee5bcb7.zip `
  --output runs/quality/experiment_c.json
$LASTEXITCODE
```

Exit `0` means all thresholds passed; `1` means a quality threshold failed;
`2` means evidence is missing, malformed, or inconsistent. The output JSON
records the status, metrics, checks, and provenance. Hashes in the export are
recorded provenance; add `--checkpoint PATH` and `--dataset-manifest PATH` to
recompute and verify hashes from actual files. See the
[Phase 1 guide](docs/mlops_phase1.md) for the full input contract, optional
expected-hash arguments, ZIP limit, and limitations.

## Tests and CI

Run the GPU-free tests and checks:

```powershell
python -m unittest discover -s tests -p test_validate_model.py -v
python -m unittest discover -s tests -p test_error_analysis.py -v
python -m unittest discover -s tests -p test_training_tools.py -v -k DataChecks
python src/analysis/validate_model.py --check-config --config configs/model_quality.yaml
ruff check src/analysis/validate_model.py tests/test_validate_model.py
ruff format --check src/analysis/validate_model.py tests/test_validate_model.py
git diff --check
```

The full local and mocked test suite runs with
`.\venv\Scripts\python.exe -m pytest tests/ -q` (the unqualified `python` here is
a separate Conda environment without the serving dependencies).

Install the pinned test dependencies listed in .github/workflows/ci.yml.
CI runs on pull requests targeting main and pushes to main,
using Python 3.10 and 3.12 with MLflow 3.17.2.
Tests require no GPU, dataset, trained checkpoint, or remote tracking server.
The transfer test uses temporary local MLflow storage.
These checks do not deploy models or change the champion alias.

## Jalon de mi-parcours

Les livrables de mi-parcours sont dans `docs/mi_parcours/` : rapport (PDF), pitch (PDF et PPTX) et sources LaTeX du rapport.

### Reproduire les résultats

```powershell
git clone https://github.com/Nourchenne/ParkVision.git
cd ParkVision
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-training.txt
dvc remote modify dagshub --local access_key_id VOTRE_JETON_DAGSHUB
dvc remote modify dagshub --local secret_access_key VOTRE_JETON_DAGSHUB
dvc pull -r dagshub
dvc repro
python src/models/train.py --config configs/train_b.yaml --check
```

Le jeton DagsHub reste personnel : il est écrit dans `.dvc/config.local`, qui n'est pas suivi par Git.

### Paramètres du pipeline (`params.yaml`)

La graine du mélange des journées et les proportions du découpage sont dans `params.yaml` (section
`prepare_split`) et déclarées dans `dvc.yaml`. DVC les surveille : modifier une valeur puis lancer
`dvc repro` relance `prepare_split`, et ensuite `prepare_yolo` puisque le manifeste change.
`dvc status` montre quel paramètre a changé. Les valeurs par défaut (graine 42, coupures à 0,70 et
0,90) sont celles du découpage publié : ne les changez pas si vous voulez retrouver les mêmes
résultats et le même lot de test de 1 029 images.

### Entraînement et évaluation finale dans le pipeline DVC

`dvc dag` montre la chaîne `prepare_split → prepare_yolo → train → evaluate`. L'étape `train` tourne sur
GPU hors de cette machine (Colab) : elle est déclarée mais marquée `frozen`. L'étape `evaluate` se relance en
local (environ 2 minutes sur CPU) et produit l'évaluation finale sur le lot de test :

```powershell
python src/models/fetch_champion.py   # checkpoint du registre (version figée dans params.yaml) -> models/champion.pt
dvc repro evaluate                    # écrit reports/evaluation_test/
dvc metrics show
```

Résultats et explications : [docs/evaluation_finale.md](docs/evaluation_finale.md).

Suivi des expériences : https://dagshub.com/Nourchenne/ParkVision.mlflow (runs `A_yolov8n_baseline`, `B_yolov8s_baseline`, `C_yolo26n`).
