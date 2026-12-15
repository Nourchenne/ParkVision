# Entraînement continu minimal

Le cahier des charges demande une boucle « détecter, entraîner, évaluer, valider ». Chaque maillon existait
déjà ([limites_mlops.md](limites_mlops.md), section 2) mais personne ne les reliait. Ce document décrit le
**maillon de décision** : un script qui lit les évaluations et les journaux déjà produits et dit **s'il faut
réentraîner** et **si un candidat peut remplacer le champion**.

Il ne fait que décider. Il **ne lance aucun entraînement** (il faut un GPU et les données) et **ne touche jamais
au registre** : la promotion reste manuelle (`configs/registry_policy.yaml`, `promotion.enabled: false`). Un test
vérifie que le script n'importe ni MLflow ni le registre.

- Script : [`src/models/continuous_training.py`](../src/models/continuous_training.py)
- Configuration : [`configs/continuous_training.yaml`](../configs/continuous_training.yaml) ; les seuils du
  quality gate restent dans `configs/model_quality.yaml` (une seule source)
- Workflow GitHub (manuel) : [`.github/workflows/continuous-training.yml`](../.github/workflows/continuous-training.yml)
- Tests : `tests/test_continuous_training.py`

## Les trois signaux

| Signal | Source | Réentraînement demandé quand |
|---|---|---|
| Qualité du champion | `reports/evaluation_test/metrics.json` (sous-ensemble propre) | la MAE des places libres dépasse 0,35 ou celle des occupées dépasse 0,25 |
| Dégradation en production | journaux de prédictions (`--log`, répétable) | une règle d'alerte du monitoring se déclenche (confiance moyenne sous 0,5, ou plus de 50 % de résultats vides sur 20 prédictions) |
| Candidat (optionnel) | `--candidate-metrics` | **n'est pas** une raison de réentraîner : dit si le candidat est *éligible* à une promotion manuelle |

Un candidat est éligible s'il passe le quality gate **et** si chacune de ses MAE est au plus 0,05 au-dessus de
celle du champion (`candidate.max_mae_increase`). Sinon la décision liste les raisons du refus.

Le seuil mAP50-95 et celui du compte exact du quality gate viennent de la validation, pas du fichier
`metrics.json` de l'évaluation finale : le script les signale comme **non évalués ici** au lieu de les ignorer
en silence. Une métrique absente ou invalide est refusée (code de sortie 1), jamais remplacée par une valeur par défaut.

## Utilisation

```powershell
python src/models/continuous_training.py `
    --log reports/monitoring/demo_in_domain.jsonl --log reports/monitoring/out_of_domain.jsonl `
    --output decision.json
```

Code de sortie : 0 quand la décision est produite (quelle qu'elle soit), 1 si une entrée est invalide, 2 si
`--fail-if-retrain` est donné et qu'un réentraînement est demandé (pour un script ou un planificateur).

Sur les fichiers du dépôt, le résultat est :

```
Réentraînement demandé : OUI
  - le journal out_of_domain.jsonl déclenche confiance_basse, resultats_vides (dès la prédiction n°20)
champion : propre_mae_libres = 0.167 (limite 0.35) ok
champion : propre_mae_occupees = 0.2002 (limite 0.25) ok
non évalués ici : min_map50_95, min_exact_count_accuracy
journal demo_in_domain.jsonl : aucune alerte
journal out_of_domain.jsonl : ALERTE (confiance_basse, resultats_vides)
promotion : manuelle (jamais par ce script)
```

Le champion est dans les limites, la vidéo du domaine ne déclenche rien, la caméra hors domaine déclenche les deux règles.

## Workflow GitHub

*Actions → Continuous training check*. Il se déclenche **chaque lundi à 06:00 UTC** et à la demande (*Run
workflow*). Il lit les fichiers **versionnés** du dépôt (par défaut le journal de la vidéo de démo), affiche la
décision dans le résumé du job et la publie en artefact. Quand la décision est « OUI », il ouvre **une seule issue**
(« Retraining requested… ») pour qu'une personne lance l'entraînement : s'il en existe déjà une ouverte, il n'en
crée pas d'autre. Il n'utilise aucun secret, seulement le jeton que GitHub donne au job (lecture du dépôt, écriture
des issues), et passe ses entrées par l'environnement (pas d'injection possible dans le script).

## Ce que ce n'est pas

- **Pas un réentraînement automatique.** Quand la décision est « OUI », la suite reste humaine : annoter les
  nouvelles images, entraîner (`Dockerfile.training` ou Colab, [training_workflow.md](training_workflow.md)),
  évaluer (`dvc repro evaluate`), puis relancer ce script avec `--candidate-metrics`.
- **Un signal hors domaine n'est pas guéri par un réentraînement sur les mêmes données.** La décision « OUI »
  de la caméra de surveillance dit que le modèle ne généralise pas à ce parking ; il faut d'abord des images
  annotées de ce parking (voir [camera_split.md](camera_split.md)).
- **Le déclenchement planifié ne voit que ce que le dépôt contient.** Chaque lundi, il évalue le champion et le
  journal de démonstration : tant que les vrais journaux de production ne sont pas versionnés, il ne peut pas
  détecter une dérive réelle, seulement un champion qui ne passerait plus la porte qualité.
- **Les journaux de production ne sont pas dans le dépôt** : seul le journal de démonstration l'est. Pour une
  vraie décision, lancer le script en local sur le journal du service
  (`PARKVISION_MONITORING_LOG`, [monitoring.md](monitoring.md)).
