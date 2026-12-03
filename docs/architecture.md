# Architecture de ParkVision

ParkVision détecte les places de parking libres et occupées sur une image ou une vidéo. Le schéma
montre la chaîne complète, du navigateur jusqu'au modèle, avec le stockage des données et des modèles,
le pipeline DVC, l'orchestration et l'intégration continue.

![Architecture de ParkVision](architecture.png)

*Source du schéma : [`architecture.mmd`](architecture.mmd) (texte Mermaid, versionné), image générée :
[`architecture.png`](architecture.png) et [`architecture.svg`](architecture.svg). Pour le modifier, éditer
le `.mmd` puis lancer `python docs/render_architecture.py` (voir la fin de ce document).*

## Lire le schéma

Le schéma a trois voies. Les couleurs indiquent le rôle : **bleu** interface, **vert** application,
**violet** modèle et suivi d'expériences, **orange** stockage, **rouge** outillage (orchestration, CI,
monitoring).

### 1. Utilisation (à droite) : ce qui tourne sur le poste

1. Le **navigateur** ouvre le **frontend** (React 19, TypeScript, Vite), servi par nginx sur le port 5173.
   Il propose trois façons d'envoyer une image (dépôt, galerie d'exemples, webcam) et l'analyse de vidéo.
2. Le frontend parle à l'**API FastAPI** (port 8000) en REST et en WebSocket. nginx fait le relais.
   Routes principales : `/predict` et `/predict/visualize` (image), `/video/*` (sessions vidéo),
   `/health`, `/ready` et `/model-info` (état du service et du modèle).
3. L'API appelle le **moteur d'inférence** : le champion chargé comme modèle MLflow (PyFunc), un YOLOv8s
   exécuté par PyTorch sur CPU. Les **sessions vidéo** (OpenCV, yt-dlp pour YouTube) échantillonnent des
   images et les envoient au même moteur.
4. Le modèle vient du **cache vérifié** : au démarrage, l'API lit le registre (alias `champion` résolu en
   une version exacte), télécharge le paquet une fois, vérifie son empreinte SHA-256 et le garde dans
   `~/.parkvision/model-cache`. L'API **n'écrit jamais** dans le registre.
5. Si on l'active (`PARKVISION_MONITORING_ENABLED`), chaque prédiction ajoute une ligne à un **journal
   JSONL borné**. `monitor_report.py` en tire un rapport, deux règles d'alerte et une courbe de confiance.

Tout reste sur `127.0.0.1` : l'API refuse les accès vidéo hors boucle locale.

### 2. Stockage et suivi (au milieu) : DagsHub

- **Stockage DVC (S3)** : les données brutes PKLot (`data/raw`), récupérées avec `dvc pull`.
- **MLflow Tracking et Model Registry** : les runs d'entraînement et le modèle `ParkVision-Detector`. La
  version 2 (YOLOv8s de l'expérience B) porte l'alias `champion`.

### 3. Pipeline DVC (à gauche) : du jeu de données à l'évaluation

`prepare_split` (découpage par journée, graine et proportions dans `params.yaml`) puis `prepare_yolo`
(listes au format YOLO) produisent les données d'entraînement. `train` s'exécute sur **GPU hors de la
machine** (Colab, T4) : l'étape est déclarée mais n'est pas relancée en local. Son modèle est enregistré
dans le registre, puis `fetch_champion.py` en exporte la version figée pour `evaluate`, qui mesure le
modèle sur le **lot de test** (1 029 images). **Prefect** lance les deux étapes de préparation
(`dvc repro`) dans le flux `parkvision-pipeline`, planifiable avec le déploiement `parkvision-nightly`.

### En haut à droite : le circuit de livraison

Chaque changement passe par une pull request sur **GitHub**, fusionnée en *squash*. **GitHub Actions**
exécute `quality` (ruff, mypy, pytest avec couverture), `frontend` (lint, tests, build) et
`docker-security` (construction de l'image du backend et analyse Trivy). Quand ces trois jobs sont verts
sur `main`, un quatrième, `publish-image`, publie l'image du backend dans le **GitHub Container Registry**
(`ghcr.io`, étiquettes `latest` et `sha-<commit>`) ; une pull request ne publie jamais. L'image se récupère
et se lance avec les commandes du [README](../README.md#docker-image-github-container-registry).

## Où se trouve chaque composant

| Composant | Dans le dépôt | Documentation |
|---|---|---|
| Frontend | `frontend/` | [Phase 3, vidéo](mlops_phase3_video_mvp.md) |
| API et sessions vidéo | `src/api/` | [Phase 3, service](mlops_phase3_fastapi.md) |
| Cache de modèle vérifié, registre | `src/api/model_cache.py`, `src/models/registry*.py` | [Phase 2](mlops_phase2.md) |
| Monitoring | `src/api/monitoring.py`, `src/analysis/monitor_report.py` | [monitoring.md](monitoring.md) |
| Pipeline DVC | `dvc.yaml`, `params.yaml`, `src/data/` | [evaluation_finale.md](evaluation_finale.md) |
| Entraînement, transfert MLflow | `src/models/train.py`, `src/utils/transfer_run.py` | [training_workflow.md](training_workflow.md) |
| Orchestration Prefect | `orchestration/` | [orchestration.md](orchestration.md) |
| Intégration continue, image Docker et registry | `.github/workflows/ci.yml`, `Dockerfile.backend`, `docker-compose.yml` | [testing.md](testing.md), [README](../README.md#docker-image-github-container-registry) |

## Ce que le schéma ne montre pas

- **Pas de déploiement continu ni d'environnements séparés** : le projet est une démonstration locale.
- **L'inférence ONNX** n'est pas branchée sur l'API : elle est mesurée à part ([onnx.md](onnx.md)).
- **Le flux des données de la CI** (cache, artefacts, secrets) n'est pas détaillé.

## Régénérer le schéma

```powershell
python docs/render_architecture.py
```

Le script charge Mermaid (version figée 11.4.1, depuis jsDelivr), le fait exécuter par Edge ou Chrome sans
fenêtre, et écrit `architecture.svg` et `architecture.png`. Un autre navigateur peut être indiqué avec la
variable `BROWSER_BIN`. GitHub affiche aussi le texte Mermaid directement :

```mermaid
flowchart LR
  NAV["Navigateur"] --> FE["Frontend React"] --> API["API FastAPI"] --> MS["YOLOv8s (MLflow PyFunc)"]
  MS --- CACHE[("Cache vérifié")]
  CACHE --- MLF[("Model Registry DagsHub")]
```

*(Version miniature de la chaîne principale ; le schéma complet est l'image ci-dessus.)*
