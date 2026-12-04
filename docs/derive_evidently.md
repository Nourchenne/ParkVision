# Rapport de dérive avec Evidently

Le monitoring ([monitoring.md](monitoring.md)) déclenche des alertes à seuil fixe (confiance moyenne, part de
résultats vides). Ce document ajoute la **comparaison statistique** : on compare la distribution des
prédictions d'un journal à celle d'un journal de référence, avec les tests d'[Evidently](https://www.evidentlyai.com/).

- Script : [`src/analysis/drift_report.py`](../src/analysis/drift_report.py) (lecture seule, les journaux ne
  sont jamais modifiés).
- Dépendance **optionnelle** : [`requirements-monitoring.txt`](../requirements-monitoring.txt). Evidently 0.7
  exige pandas 2 (pas 3) : à installer dans un environnement à part, sans toucher à celui du service.
- Tests : `tests/test_drift_report.py` (sans Evidently, avec un faux rapport).

## Utilisation

```powershell
python -m pip install -r requirements-monitoring.txt
python src/analysis/drift_report.py reports/monitoring/demo_in_domain.jsonl reports/monitoring/out_of_domain.jsonl `
    --json reports/monitoring/derive.json --html reports/monitoring/derive.html
```

Le premier journal est la **référence** (fonctionnement normal), le second le journal **courant**. Le code de
sortie est 2 si au moins la moitié des variables dérivent (`--drift-share`), 0 sinon, 1 si un journal a moins de
20 prédictions réussies ou si Evidently n'est pas installé. Le rapport HTML complet pèse plusieurs Mo : il
n'est pas versionné, seul le résumé `reports/monitoring/derive.json` l'est.

## Ce qui est comparé

Uniquement les **sorties** du modèle, les seules données conservées (l'image n'est jamais enregistrée) :

| Variable | Sens |
|---|---|
| `total` | nombre de places détectées par image |
| `occupied_share` | part de places occupées parmi les places détectées |
| `conf_mean`, `conf_min` | confiance moyenne et minimale |
| `no_detection` | 1 si l'image n'a aucune détection |

Une variable est **en dérive** quand la p-valeur du test d'Evidently (Kolmogorov-Smirnov pour les variables
continues, test Z pour les proportions) est sous 0,05. Une variable sans aucune mesure dans l'un des deux
journaux (la confiance d'un journal où rien n'est jamais détecté) est ignorée et listée dans
`variables_ignorees` : Evidently refuse une colonne entièrement vide.

## Résultat mesuré

Référence : vidéo de démo PKLot (37 prédictions) ; courant : caméra de surveillance hors domaine (317).

| Variable | p-valeur | Verdict |
|---|---|---|
| `total` | 9,4e-51 | dérive |
| `occupied_share` | 1,8e-09 | dérive |
| `conf_mean` | 1,8e-09 | dérive |
| `conf_min` | 1,2e-03 | dérive |
| `no_detection` | 0 | dérive |

**5 variables sur 5 en dérive : dérive détectée**, en accord avec les alertes à seuil du monitoring.

Contrôle négatif : la vidéo de démo coupée en deux moitiés (18 et 19 prédictions, abaissement temporaire du
minimum à 15) donne **1 variable sur 5** (`total`, dont les valeurs sont très discrètes) : pas de dérive au
seuil de 50 %. Ce contrôle est petit ; il montre que la décision n'est pas déclenchée par n'importe quelle
comparaison, pas qu'elle est calibrée.

## Limites

- Dérive des **sorties**, pas des entrées : une dérive d'image qui ne change pas les détections n'est pas vue.
- Les tests de signification sur peu de prédictions, ou sur une variable presque constante, sont fragiles ;
  `--drift-share` et le minimum de 20 prédictions limitent le risque sans l'annuler.
- Le rapport est lancé à la main (ou depuis un script) : il n'est pas planifié, pas relié aux alertes en ligne.
