# Orchestration Prefect du pipeline de données

Prefect enchaîne les deux étapes DVC de préparation des données et en garde l'historique
(état, durée, journaux). Ce document suffit à reproduire une exécution réussie sans avoir
jamais utilisé Prefect.

## Ce que fait le flux

Le flux `parkvision-pipeline` ([`orchestration/parkvision_flow.py`](../orchestration/parkvision_flow.py))
contient deux tâches qui s'exécutent l'une après l'autre. Chacune appelle `dvc repro` sur
une étape de [`dvc.yaml`](../dvc.yaml), avec une nouvelle tentative en cas d'échec :

| Tâche | Étape DVC | Produit |
|---|---|---|
| `prepare_split` | `prepare_split` | `data/processed/split_manifest.csv` (découpage par journée) |
| `prepare_yolo` | `prepare_yolo` | `data/processed/yolo/` (images et listes au format YOLO) |

Une **troisième tâche**, `training_decision`, vient ensuite : elle lit l'évaluation du champion et
décide s'il faut réentraîner ([entrainement_continu.md](entrainement_continu.md)). Elle ne fait que
**lire** : elle ne réentraîne rien et ne touche pas au registre. Un réentraînement demandé est écrit
comme avertissement dans le journal de l'exécution, pas comme un échec.

**Limite à connaître : le flux ne prépare que les données et décide.** L'entraînement se fait sur
Colab et ne fait pas partie du flux.

## Préparer l'environnement

Prefect est installé **uniquement** avec les outils d'entraînement, dans un environnement
séparé de celui du backend :

```powershell
pip install -r requirements-training.txt "dvc[s3]"
```

Prefect 3.8.8 exige `fastapi >= 0.139`, alors que le backend et la CI sont épinglés à
`fastapi==0.115.12`. **Ne pas installer Prefect dans l'environnement du backend** (et ne
pas mélanger les deux) : ce conflit est la raison pour laquelle `prefect` est dans
`requirements-training.txt` et pas dans `requirements-serving.txt`. Pour la même raison,
les tests `tests/test_prefect_flow.py` et `tests/test_serve_pipeline.py` sont ignorés dans
la CI, où Prefect n'est pas installé.

Les étapes ont besoin des données : `dvc pull -r dagshub` (extra `dvc[s3]` et identifiants
DagsHub personnels, voir le README). Si `dvc status` répond « Data and pipelines are up to
date », elles sont déjà là.

## Lancer le flux

Deux terminaux, depuis la racine du projet.

**Terminal 1** : le serveur Prefect (à laisser tourner) :

```powershell
prefect server start
```

L'interface est alors sur <http://127.0.0.1:4200>.

**Terminal 2** : pointer vers ce serveur et lancer le flux :

```powershell
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python orchestration/parkvision_flow.py
```

### À quoi ressemble une exécution réussie

Dans le terminal :

```
Flow run 'abiding-flamingo' - Beginning flow run 'abiding-flamingo' for flow 'parkvision-pipeline'
Stage 'prepare_split' didn't change, skipping
Data and pipelines are up to date.
Task run 'prepare_split-aa2' - Finished in state Completed()
Stage 'prepare_yolo' didn't change, skipping
Data and pipelines are up to date.
Task run 'prepare_yolo-3e8' - Finished in state Completed()
Flow run 'abiding-flamingo' - Finished in state Completed()
```

Dans l'interface (*Runs*), l'exécution est **Completed** avec ses deux tâches. La frise
montre `prepare_split` puis `prepare_yolo`, l'une après l'autre :

![Exécution du flux déclenchée par le déploiement](../reports/orchestration/flow_run_deployment.png)

Exécution lancée à la main (`python orchestration/parkvision_flow.py`) :
[`reports/orchestration/flow_run_manual.png`](../reports/orchestration/flow_run_manual.png).

### « skipped » est un résultat correct

**DVC saute une étape quand ses dépendances et sa commande n'ont pas changé** depuis la
dernière exécution (`dvc.lock`). Un message « didn't change, skipping » n'est donc ni une
erreur ni un échec : les sorties sont déjà à jour. La tâche Prefect finit alors en état
`Completed` en quelques secondes, ce qui est exactement ce que montre la capture ci-dessus
(chaque tâche dure environ 5 secondes).

Les étapes ne se réexécutent réellement que si `data/raw`, le script de l'étape ou
`dvc.lock` changent. Une deuxième exécution immédiate montre donc toujours des étapes
sautées.

## Gestion des erreurs et reprise

Tout est dans [`orchestration/parkvision_flow.py`](../orchestration/parkvision_flow.py), en trois mécanismes :

| Mécanisme | Réglage | Effet |
|---|---|---|
| **Reprise** | `retries=2`, `retry_delay_seconds=[10, 60]` | une étape DVC qui échoue est relancée deux fois, après 10 s puis 60 s : une coupure réseau passagère vers le stockage DVC se corrige seule |
| **Délai maximal** | `timeout_seconds=1800` (300 pour la décision) | une étape bloquée est interrompue au lieu d'être attendue sans fin |
| **Échec définitif** | hook `on_failure=record_failure` | quand les reprises sont épuisées, il écrit l'étape, le code de retour et l'heure dans un journal, une seule fois (pas à chaque essai) |

Quand une tâche échoue pour de bon, **le flux s'arrête** : `prepare_yolo` ne démarre pas sur un découpage
incomplet. `run_stage` transforme l'échec de la commande en `StageFailed`, qui garde le nom de l'étape et le
code de retour : le message d'erreur dit lequel des deux `dvc repro` a échoué, et pas seulement qu'un
processus a renvoyé un code non nul.

**Journal des échecs** : `~/.parkvision/orchestration/failures.jsonl` (ou le fichier de la variable
`PARKVISION_FAILURE_LOG`), une ligne JSON par échec définitif :

```json
{"at_utc": "2026-12-12T22:30:41+00:00", "task": "prepare_split", "stage": "prepare_split", "returncode": 9, "error": "StageFailed: stage 'prepare_split' failed with exit code 9"}
```

Il est écrit **hors du dépôt**, et une erreur d'écriture (dossier inaccessible) ne masque pas l'échec de la tâche.
Les reprises et l'échec définitif se voient aussi dans l'interface Prefect : la tâche passe par *Retrying*
puis *Failed*.

**Ce qui est vérifié** par des tests qui exécutent de vrais flux Prefect locaux
(`tests/test_prefect_resilience.py`) : un échec passager est repris et le flux réussit ; un échec permanent
donne exactement trois essais, un seul enregistrement, et l'étape suivante n'est jamais atteinte ; un journal
inaccessible ne change pas le résultat ; la décision échoue bruyamment si elle ne peut pas être produite.
**Ce qui ne l'est pas** : le délai maximal n'est vérifié que par sa valeur configurée (pas de test qui attend 30 minutes),
et aucune capture de l'interface ne montre une reprise réelle.

## Créer le déploiement

Un flux lancé à la main s'exécute une fois. Un **déploiement** permet de le déclencher à
la demande depuis l'interface ou en ligne de commande, et de le planifier.
[`orchestration/serve_pipeline.py`](../orchestration/serve_pipeline.py) crée le déploiement
`parkvision-nightly` et le sert.

Avec le serveur Prefect démarré (terminal 1) et `PREFECT_API_URL` défini :

```powershell
python orchestration/serve_pipeline.py
```

Le déploiement est planifié **tous les jours à 03:00** (heure de la machine). Variantes :

```powershell
python orchestration/serve_pipeline.py --no-schedule        # déclenchement manuel seulement
python orchestration/serve_pipeline.py --cron "0 6 * * 1"   # tous les lundis à 06:00
```

Ce processus **doit rester ouvert** : il exécute les runs demandés et planifiés. L'arrêter
(Ctrl+C) met le déploiement hors service. Dans un troisième terminal, on déclenche une
exécution à la demande :

```powershell
$env:PYTHONUTF8 = "1"
prefect deployment run "parkvision-pipeline/parkvision-nightly"
```

On peut aussi cliquer sur **Run** dans la page du déploiement. `PYTHONUTF8=1` évite une
erreur d'affichage de la console Windows (`UnicodeEncodeError`) : l'exécution est créée
dans tous les cas.

La page *Deployments* montre le déploiement (planification « At 03:00 AM every day », état
Ready) et ses exécutions :

![Déploiement parkvision-nightly](../reports/orchestration/deployment.png)

## Limites connues

- **Seules la préparation des données et la décision d'entraînement sont orchestrées** : l'entraînement (Colab), la
  validation, l'enregistrement du modèle et son déploiement ne le sont pas.
- **Le déploiement n'est actif que tant que `serve_pipeline.py` tourne**, et la
  planification n'est exécutée que si la machine est allumée à 03:00. Il n'y a ni *work
  pool* ni worker : pour un usage de production, il faudrait un serveur toujours allumé.
- **Le serveur Prefect est local** : son état est dans `~/.prefect` sur chaque machine.
  L'historique n'est pas partagé entre les membres de l'équipe.
- **Pas de notification** en cas d'échec : il faut regarder l'interface.
- **Deux environnements Python** sont nécessaires à cause du conflit `fastapi` décrit plus
  haut.
