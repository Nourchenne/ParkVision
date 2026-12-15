# Limites assumées du projet (MLOps)

ParkVision a été cadré comme une **démonstration locale, sans infrastructure cloud** : le service
tourne sur le poste (boucle locale uniquement, sans base de données, sans écriture dans le registre), les
données et les modèles sont sur DagsHub, et l'entraînement se fait sur un GPU externe (Colab).

Dans ce cadre, six exigences d'un cycle MLOps complet ont été examinées une par une. Cinq sont
maintenant **couvertes**, au moins en partie, et une reste **non couverte**. Ce sont des **choix**,
pas des oublis : pour chacune, ce document dit ce qui a été fait, pourquoi on s'est arrêté là, et ce
qu'il faudrait pour aller jusqu'au bout.

| # | Exigence | Statut | Ce qui est en place | Ce qui manque encore |
|---|---|---|---|---|
| 1 | Déploiement continu (recette puis production) | partiel | CI complète, image du backend publiée sur GHCR, **déploiement automatique en recette** (l'image publiée est tirée, lancée et vérifiée, puis étiquetée `staging`), promotion manuelle vers `production` avec approbation | un hébergeur : le service est volontairement local, rien n'est exposé |
| 2 | Réentraînement automatique sur dégradation | partiel | décision de réentraînement automatique (`continuous_training.py`), workflow GitHub **planifié chaque lundi** qui ouvre une issue quand un réentraînement est demandé, porte qualité, évaluation reproductible | le lancement automatique d'un entraînement : pas de vérité terrain en production, pas de GPU automatisable |
| 3 | Environnements dev / staging / prod | partiel | alias de registre `staging` et `production` à côté de `champion`, configuration par variables | des environnements d'exécution séparés : rien à isoler sans cible de déploiement |
| 4 | Alertes Prometheus + Grafana | couvert | `/metrics`, Prometheus avec quatre règles d'alerte, tableau de bord Grafana, profil `docker compose` « monitoring » | Alertmanager : aucune notification n'est envoyée |
| 5 | Détection de dérive (Evidently, Alibi Detect) | couvert | rapport Evidently sur les journaux de prédiction, alertes sur la confiance et le taux de résultats vides, prouvées par mesure | une dérive mesurée sur les **entrées** (le service ne garde aucune image) |
| 6 | Validation croisée | non couvert | découpage par journée, lot de test fixe, protocole d'évaluation figé, découpage par caméra prêt | les entraînements par pli, sur GPU |

## 1. Déploiement continu vers la recette puis la production

**Ce qui est en place.** Le déploiement continu va jusqu'à la **recette** : après la publication de
l'image, le job `deploy-staging` la **tire** du registre par son étiquette de commit (elle n'est pas reconstruite),
la lance comme un utilisateur le ferait, puis vérifie avec `scripts/check_deployment.py` que `/health` répond 200 et
que `/ready` répond comme attendu (503 `model_unavailable` sans identifiants du registre, 200 si le champion est
chargé). Seulement alors l'image reçoit aussi l'étiquette `staging`. Le workflow manuel *Promote an image to
production* donne l'étiquette `production` à **la même image** (même empreinte, rien n'est reconstruit) et refuse toute
image qui n'est pas celle de la recette ; il passe par l'environnement GitHub `production`, où un mainteneur peut
exiger une approbation (Settings → Environments → production → Required reviewers : réglage à faire dans GitHub, il
n'est pas dans le dépôt). Chaque étiquette de commit reste dans le registre : un retour arrière consiste à relancer
le service depuis l'étiquette précédente.

Le reste de la chaîne : chaque pull request et chaque push sur `main` déclenchent la CI : qualité
Python (ruff, mypy, pytest avec couverture, Python 3.10 et 3.12), frontend (lint, tests, build) et
construction de l'image du backend avec analyse Trivy. Sur un `main` vert, l'image est publiée dans
GitHub Container Registry (étiquettes `latest` et `sha-<commit>`). Le service se lance partout de la même
façon (`docker compose up --build`), et un test de fumée manuel (`src/api/smoke_test.py`) vérifie le
champion. Le champion peut être remplacé sans redémarrage par un point d'accès local opt-in
(`/internal/model/reload`).

**Pourquoi ce n'est pas complet.** La « recette » est une instance éphémère sur la machine du job : elle
prouve que l'image publiée démarre et répond, mais rien ne tourne en continu ailleurs. Il n'y a pas d'hébergeur ni de
budget, et le service n'est pas conçu pour être exposé : il refuse les accès hors boucle locale, n'a pas
d'authentification et ne chiffre rien. Et sans identifiants du registre (aucun secret n'est donné au job), la
recette ne charge pas le champion : elle ne vérifie donc pas une prédiction de bout en bout.

**Pour aller jusqu'au bout.**
- Un hébergeur, et un job de déploiement qui y tire l'image étiquetée par commit, avec les identifiants du
  registre en secret, pour que `check_deployment.py --require-ready` et le test de fumée du champion
  (`src/api/smoke_test.py`) passent sur une vraie instance.
- Activer l'approbation manuelle de l'environnement `production` dans les réglages GitHub.
- Retour arrière automatisé : redéployer l'étiquette précédente.
- Authentification, TLS et exposition réseau maîtrisée : c'est un changement de conception du service.

## 2. Réentraînement automatique déclenché par une dégradation des métriques (partiel)

**Ce qui est en place.** Chaque maillon existe, mais l'enchaînement reste **manuel** :
- *Détecter* : le monitoring signale une dégradation (deux règles d'alerte, code de sortie 2).
- *Entraîner* : l'entraînement est reproductible (configuration `configs/train_b.yaml`, graine fixe,
  paramètres versionnés) et s'exécute sur Colab ; l'étape est déclarée dans le pipeline DVC mais marquée
  externe.
- *Évaluer* : l'évaluation sur le lot de test se relance en local avec `dvc repro evaluate`.
- *Valider* : la porte qualité (`src/analysis/validate_model.py`, `configs/model_quality.yaml`) exige
  par exemple un mAP50-95 d'au moins 0,85, une MAE du comptage d'au plus 0,35 (libres) et 0,25 (occupées),
  et 74 % de comptes exacts.
- *Promouvoir* : la politique de sélection (`configs/registry_policy.yaml`) a la promotion automatique
  **désactivée** (`promotion.enabled: false`) ; la promotion et le retour arrière se font à la main, avec
  une raison et un verrou partagé ([Phase 2](mlops_phase2.md)).

**Mise à jour.** Le maillon de décision existe maintenant : `src/models/continuous_training.py` lit l'évaluation du champion et les journaux, dit s'il faut réentraîner et si un candidat peut être promu à la main ([entrainement_continu.md](entrainement_continu.md)), avec un workflow GitHub planifié chaque lundi, qui ouvre une issue quand un réentraînement est demandé. Il ne lance toujours aucun entraînement et ne promeut rien.

**Pourquoi ce n'est pas fait.**
- **Pas de vérité terrain en production.** Le monitoring voit qu'une entrée est hors domaine, mais ne sait
  pas ce qu'il y a sur l'image : réentraîner automatiquement sur des images non annotées n'a pas de sens.
- **Le GPU n'est pas automatisable ici** : l'entraînement tourne sur Colab, qu'aucune étape de CI ne peut
  lancer.
- **La promotion automatique est un choix de prudence** : un détecteur dont les comptes alimentent une
  décision ne doit pas changer sans validation humaine tant que les seuils ne sont pas réglés.

**Pour aller jusqu'au bout.**
1. Une boucle d'annotation : les images signalées par le monitoring sont collectées (avec accord),
   annotées, puis ajoutées au jeu de données versionné.
2. Un exécuteur GPU à la demande (cloud ou machine dédiée), lancé par Prefect ou GitHub Actions quand une
   alerte persiste.
3. Entraînement, évaluation sur le test, porte qualité, enregistrement comme candidat.
4. Activer la politique de promotion avec ses seuils (`promotion.enabled`, verrou partagé), et un retour
   arrière automatique si les métriques se dégradent après promotion.

## 3. Séparation en environnements dev / staging / prod (partiel)

**Ce qui est en place.** Un seul environnement : le poste local. La configuration passe par des variables
d'environnement (`.env`, variables `PARKVISION_*`), ce qui permet d'exécuter la même image avec des
réglages différents. Les tests s'exécutent sans réseau, sans jeton et avec un faux modèle : la CI n'a
besoin d'aucun secret pour valider le code. Le registre (DagsHub) est unique, et l'alias `champion`
désigne le modèle servi.

**Mise à jour.** Les statuts du registre existent maintenant : l'alias `production` suit le champion et
l'alias `staging` désigne le candidat en attente (version 3, YOLO26n), posés par
`python -m src.models.stage_aliases --staging 3`. L'API charge toujours `champion`.

**Pourquoi ce n'est pas fait.** Sans cible de déploiement (voir 1), il n'y a rien à isoler : un
« staging » ne serait qu'une copie locale de l'environnement de développement.

**Pour aller jusqu'au bout.**
- Un alias du registre par environnement (par exemple `staging` et `champion` pour la production), ou un
  registre par environnement, de sorte qu'un essai ne change jamais le modèle de production.
- Un fichier de configuration et des secrets propres à chaque environnement GitHub.
- Une promotion de la recette vers la production par changement d'alias, après test de fumée.

## 4. Alertes Prometheus et Grafana (couvert)

**Ce qui est en place.** Le service expose `/health` et `/ready`, renvoie la latence du serveur à chaque
prédiction (et l'interface mesure la latence côté client). Un **monitoring par fichier** (opt-in, borné)
enregistre chaque prédiction ; un script en tire l'agrégat (requêtes, taux d'erreur, latence médiane et p95,
confiance moyenne, part de résultats vides), applique **deux règles d'alerte** et trace la courbe de
confiance ([monitoring.md](monitoring.md)). La page API Diagnostics de la console et l'interface de Prefect
couvrent le reste de la visibilité.

**Mise à jour.** Une première version de cette pile existe maintenant : `/metrics` (opt-in), Prometheus avec les deux règles d'alerte du monitoring traduites, un tableau de bord Grafana et un profil `docker compose` « monitoring » ([monitoring_prometheus.md](monitoring_prometheus.md)). Il manque Alertmanager (aucune notification n'est envoyée) et le démarrage réel des conteneurs n'a pas été vérifié sur la machine de développement.

**Pourquoi ce n'est pas fait.** Prometheus, Alertmanager et Grafana sont des services à faire tourner en
continu, avec un point d'accès `/metrics` exposé. Le service est local, sans base de données ni
exposition, par conception ; un ancien tableau de bord serveur a d'ailleurs été retiré et un test
l'empêche de revenir.

**Pour aller jusqu'au bout.**
- Ajouter `/metrics` (bibliothèque `prometheus_client`) : compteur de requêtes et d'erreurs, histogramme de
  latence, jauge de confiance moyenne.
- Une configuration Prometheus qui collecte ces mesures, et les deux règles d'alerte **déjà écrites**
  (confiance moyenne sous 0,5 ; plus de la moitié de résultats vides sur les 20 dernières prédictions)
  traduites en règles Prometheus.
- Alertmanager vers un e-mail ou un canal de messagerie, et un tableau de bord Grafana reprenant la courbe
  de confiance et le nombre de détections par image.
- Un profil `docker compose` « monitoring » pour lancer le tout localement.

## 5. Détection de dérive au sens formel (Evidently, Alibi Detect) (couvert sur les sorties)

**Ce qui est en place : une détection de dérive, simplement pas outillée par une bibliothèque dédiée.**
Le monitoring surveille la **confiance de détection** et le **taux de résultats vides**. Ce sont les deux
signaux qui bougent quand la distribution des images change, et la preuve a été **mesurée** avec le vrai
modèle champion :

| | Vidéo de démo (dans le domaine) | Caméra de surveillance (hors domaine) |
|---|---|---|
| Images analysées | 37 | 317 |
| Détections par image | 40,7 | 0,0 |
| Images sans aucune détection | 0 % | 97,2 % |
| Confiance moyenne | 0,939 | 0,358 (sur les 9 images qui ont une détection) |
| Alerte | **aucune** | **dès la 20e prédiction**, sur 298 fenêtres sur 298 |

Le résultat ne dépend pas des seuils : avec 0,6 et 30 %, ou 0,8 et 50 %, la vidéo de démo reste sans
alerte et la vidéo hors domaine en déclenche sur toutes les fenêtres. Le monitoring a donc détecté, sans
aucune intervention humaine, le problème de généralisation connu du projet (voir
[camera_split.md](camera_split.md)).

**Mise à jour.** Un rapport Evidently est maintenant disponible sur ces mêmes journaux (test statistique par variable de sortie, contre un journal de référence) : voir [derive_evidently.md](derive_evidently.md). Il confirme la dérive (5 variables sur 5) ; les limites ci-dessous restent vraies pour les entrées.

**Ce que ce n'est pas.** C'est une dérive observée sur les **sorties** du modèle, pas sur les **entrées** :
- pas de test statistique (Kolmogorov-Smirnov, PSI, MMD) contre une distribution de référence ;
- aucune mesure sur les images elles-mêmes (luminosité, couleur, descripteurs du réseau) ;
- il dit **qu'**une entrée est hors domaine, pas **pourquoi** ;
- il ne voit pas une dérive qui laisserait la confiance haute (un éclairage inhabituel avec des détections
  plausibles, par exemple).

**Pourquoi ce n'est pas outillé.** Evidently et Alibi Detect comparent la distribution courante à un jeu de
référence, ce qui demande de conserver des descripteurs des entrées. Le service ne conserve volontairement
**aucune image, aucun nom de fichier ni chemin** : seul un résumé de chaque prédiction est enregistré.

**Pour aller jusqu'au bout.**
- Calculer à l'entrée un descripteur par image (luminosité et contraste moyens, histogrammes, ou
  représentation du réseau) et ne stocker que ce descripteur, jamais l'image.
- Calculer un profil de référence sur le jeu d'entraînement.
- Produire des rapports de dérive avec Evidently, planifiés par Prefect, et relier leur seuil aux règles
  actuelles pour déclencher la boucle de réentraînement (voir 2).

## 6. Validation croisée

**Ce qui est en place.** Le découpage se fait **par journée** : les images d'une même journée ne sont
jamais réparties entre deux lots, ce qui évite une fuite d'information entre images quasi identiques. Un
lot de **validation** sert à choisir, un lot de **test** de 1 029 images reste réservé à l'évaluation
finale, et un protocole d'évaluation figé (`configs/evaluation_protocol.yaml`) rend les expériences A, B et
C comparables. L'investigation par caméra ([camera_split.md](camera_split.md)) a retrouvé les trois
caméras de PKLot et un script de découpage par caméra.

**Pourquoi ce n'est pas fait.**
- **Le coût** : chaque pli est un entraînement complet de YOLO sur GPU.
- **Les images sont très corrélées** (une photo toutes les quelques minutes sur une caméra fixe) : une
  validation croisée aléatoire sur les images donnerait des scores flatteurs, car des images voisines se
  retrouveraient des deux côtés. Il faut une validation croisée **groupée**, plus coûteuse à mettre en
  place.
- La comparaison des expériences repose déjà sur un protocole unique et fixe.

**Pour aller jusqu'au bout.**
- Une validation « une caméra à la fois » : trois plis, chacun entraîné sur deux caméras et testé sur la
  troisième, jamais vue, avec les options `--train`, `--valid` et `--test` de `prepare_camera_split.py`.
- Ou cinq plis groupés par journée sur les 98 journées.
- Rapporter la moyenne et l'écart-type des métriques sur les plis. Avec trois caméras seulement, la
  variance sera élevée, et c'est une information en soi.

## Autres limites connues

Ces limites ne sont pas des exigences écartées, mais elles empêchent d'écrire que le projet est sans
défaut :

- **Le jeu de données n'est pas propre.** Trois journées ont des labels faux : 155 images du lot de test
  (15,1 %) et 99 du lot d'entraînement (1,1 %). Les résultats sur le test sont donnés deux fois, sur le lot
  complet et sur le sous-ensemble propre de 874 images ([data_audit.md](data_audit.md)).
- **Les scores mesurent des caméras déjà vues.** Le découpage par journée met les trois caméras dans les
  trois lots : les très bons scores de validation ne prouvent pas la généralisation à un parking nouveau.
- **L'orchestration ne couvre que la préparation des données** ; l'entraînement, la validation et la
  promotion du modèle restent des étapes manuelles ([orchestration.md](orchestration.md)).
- **Le service est local par conception** : boucle locale uniquement, aucune authentification, aucune
  écriture dans le registre ([service](mlops_phase3_fastapi.md)).
