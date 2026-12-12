# Métriques Prometheus et tableau de bord Grafana

Le monitoring par fichier ([monitoring.md](monitoring.md)) garde un journal et un script de rapport. Ce document
décrit la deuxième voie, celle du cahier des charges : l'API expose des **métriques Prometheus**, Prometheus les
collecte et évalue des **règles d'alerte**, Grafana affiche un **tableau de bord**. Tout est optionnel et
désactivé par défaut.

## Ce qui est exposé

`GET /metrics` (format texte Prometheus), seulement si `PARKVISION_METRICS_ENABLED=true`. Sinon la route
n'existe pas (404) et le comportement de l'API ne change pas. Aucune image, aucun nom de fichier : des
compteurs, des confiances et des durées, avec des étiquettes en nombre fixe.

| Métrique | Type | Étiquettes | Sens |
|---|---|---|---|
| `parkvision_predictions_total` | compteur | `route`, `model_version`, `status` (`ok` / `error`) | prédictions et échecs |
| `parkvision_places_detected_total` | compteur | `class_name` | places libres et occupées détectées |
| `parkvision_empty_results_total` | compteur | `route` | prédictions sans aucune détection |
| `parkvision_inference_seconds` | histogramme | `route` | durée d'inférence |
| `parkvision_confidence_mean` | histogramme | | confiance moyenne d'une prédiction |
| `parkvision_window_size` | jauge | | prédictions réussies dans la fenêtre glissante (20 au plus) |
| `parkvision_window_confidence_mean` | jauge | | confiance moyenne sur la fenêtre (NaN si rien n'est détecté) |
| `parkvision_window_empty_share` | jauge | | part de prédictions sans détection sur la fenêtre |

**Niveau système.** L'API expose aussi les métriques standard du processus (`process_cpu_seconds_total`,
`process_resident_memory_bytes`, `process_open_fds`, `process_start_time_seconds`), fournies par la
bibliothèque `prometheus_client` sans dépendance de plus. Le tableau de bord en tire le **CPU** (pourcentage d'un
cœur : `rate(process_cpu_seconds_total[1m]) * 100`) et la **mémoire résidente**. Elles viennent de `/proc` : elles
existent **dans le conteneur Docker (Linux)** et sont **absentes si l'API tourne directement sous Windows ou macOS**.
Elles décrivent le processus de l'API, pas la machine entière ni le GPU.

Les trois jauges de fenêtre sont calculées **comme le script `monitor_report.py`** : les 20 dernières
prédictions réussies, les erreurs exclues. Les trois routes alimentent les métriques : `/predict`,
`/predict/visualize` et les images échantillonnées d'une vidéo. Les métriques fonctionnent avec ou sans le
journal JSONL, et une panne de métrique n'affecte jamais une prédiction (test dédié).

Les métriques sont en mémoire : elles repartent de zéro au redémarrage de l'API, et Prometheus gère cette remise à zéro.

## Lancer la pile

Prérequis : Docker Desktop démarré et le `.env` du projet (voir le README).

```powershell
docker compose --profile monitoring up --build
```

| Service | Adresse | Rôle |
|---|---|---|
| backend | http://127.0.0.1:8000 | l'API, avec `PARKVISION_METRICS_ENABLED=true` posé par `docker-compose.yml` |
| Prometheus | http://127.0.0.1:9090 | collecte toutes les 15 s, onglet *Alerts* pour les règles |
| Grafana | http://127.0.0.1:3000 | tableau de bord **ParkVision - predictions** (dossier ParkVision), déjà provisionné |

Tous les ports sont liés à l'adresse locale. Sans le profil, `docker compose up` lance le backend et le frontend
comme avant. Le mot de passe de Grafana est `GRAFANA_ADMIN_PASSWORD` (dans `.env`) ; **sans cette variable,
c'est `admin`** : change-le, même si le port est local. Compte : `admin`.

Pour générer du trafic, utilise l'interface (galerie d'images ou vidéo) ou envoie une image :

```powershell
curl.exe -F "file=@data/raw/test/images/<une image>.jpg" http://127.0.0.1:8000/predict
curl.exe http://127.0.0.1:8000/metrics
```

## Règles d'alerte

Fichier [`monitoring/prometheus/alerts.yml`](../monitoring/prometheus/alerts.yml). Les deux premières sont les
**deux règles déjà écrites du monitoring**, avec la même fenêtre et les mêmes seuils (un test compare avec
`monitor_report.py`) :

| Alerte | Condition | Gravité |
|---|---|---|
| `ParkVisionLowConfidence` | fenêtre pleine (20) et confiance moyenne < 0,5, pendant 1 min | warning |
| `ParkVisionEmptyResults` | fenêtre pleine (20) et plus de 50 % de résultats vides, pendant 1 min | critical |
| `ParkVisionInferenceErrors` | au moins un échec d'inférence en 5 min | warning |
| `ParkVisionBackendDown` | Prometheus ne peut plus lire `backend:8000/metrics`, pendant 1 min | critical |

Pour vérifier la chaîne complète sans attendre un vrai problème : envoyer une vingtaine d'images hors domaine
(par exemple la vidéo de surveillance de `reports/monitoring/`) fait passer `ParkVisionEmptyResults` à *firing*
dans l'onglet *Alerts* de Prometheus (rappel de la mesure : 97,2 % d'images sans détection sur cette vidéo).

## Ce qui est vérifié, et ce qui ne l'est pas

- **Vérifié par des tests automatiques** : l'exposition est du texte Prometheus valide, les valeurs suivent
  les prédictions, l'opt-in (404 sans la variable), l'absence de données d'image, les erreurs comptées, les
  fenêtres identiques à `monitor_report.py`, les règles et le tableau de bord n'utilisent que des métriques
  réellement exposées, les ports sont locaux, les images sont épinglées, le fichier compose est valide.
- **Non vérifié ici** : le démarrage réel des conteneurs Prometheus et Grafana (le service Docker n'était pas
  démarré sur la machine de développement). La syntaxe du fichier compose a été validée par
  `docker compose config`, pas l'exécution.

## Limites

- **Pas d'Alertmanager** : les alertes sont visibles dans Prometheus et Grafana, mais aucun e-mail ni message
  n'est envoyé. L'ajouter demande un destinataire et un secret (SMTP ou webhook), qui ne se versionnent pas.
- **Métriques en mémoire** : pas d'historique côté API au-delà de ce que Prometheus a collecté (volumes
  `parkvision-prometheus-data` et `parkvision-grafana-data`).
- **Pas de métriques de la machine** (disque, réseau, GPU) : seulement celles du processus de l'API. Pour la
  machine entière, il faudrait un exportateur dédié (node exporter, cAdvisor).
- **Un seul processus** : l'API tourne avec `--workers 1` ; avec plusieurs processus, chacun aurait ses
  propres compteurs.
- `/metrics` n'est pas limité à l'adresse locale (Prometheus l'interroge depuis un autre conteneur) : il ne
  contient que des agrégats, et le port publié est lié à `127.0.0.1`.
