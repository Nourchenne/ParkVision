# Évaluation finale sur le lot de test

Le projet promet une évaluation finale du champion sur le lot de test depuis le début, et elle
n'avait jamais été faite. Elle est maintenant une étape du pipeline DVC (`evaluate`), qui se relance
sans intervention manuelle. Ce document donne les résultats, les deux chiffres demandés et la
procédure pour les reproduire.

## Résultats : deux chiffres, avec l'écart expliqué

Modèle évalué : **ParkVision-Detector version 2** (YOLOv8s, expérience B), seuil de confiance 0,25,
NMS 0,7, appariement IoU 0,5, `imgsz` 640. Ce sont les valeurs de
`configs/evaluation_protocol.yaml`, lues directement dans ce fichier et non modifiées.

| | Lot de test complet | Sous-ensemble propre | Validation (expérience B) |
|---|---|---|---|
| Images | **1 029** | **874** | 2 500 |
| MAE du comptage, places libres | 10,73 | **0,167** | 0,078 |
| MAE du comptage, places occupées | 10,87 | **0,200** | 0,062 |
| Images au compte exact (libres et occupées) | 71,4 % | **84,1 %** | 91,8 % |
| Places libres annotées / prédites | 55 388 / 44 635 | 40 140 / 40 280 | 73 367 / 73 527 |
| Places occupées annotées / prédites | 22 072 / 33 058 | 21 820 / 21 797 | 65 669 / 65 688 |
| Erreurs : oubli | 0 | 0 | 40 |
| Erreurs : fausse détection | 225 | 110 | 196 |
| Erreurs : double détection | 8 | 7 | 23 |
| Erreurs : confusion libre/occupée | **11 039** | 129 | 88 |

### Pourquoi deux chiffres

Le lot de test contient **155 images dont les labels sont faux** : les journées 2012-10-30 et
2012-11-07, où presque toutes les places sont annotées « libre » alors que le parking est plein
(voir [l'audit des journées](data_audit.md)). Le modèle prédit « occupée » sur ces voitures, et chaque
place devient une **confusion** : 11 039 − 129 = 10 910 confusions viennent de ces 155 images, soit
environ 70 par image. Les MAE de 10,7 du lot complet mesurent donc surtout l'erreur des labels, pas
celle du modèle.

Le **sous-ensemble propre** exclut ces deux journées (1 029 − 155 = 874 images). Les journées sont
choisies par l'audit des labels (`reports/data_audit/journees.csv`, colonne `verification`), fait avant
cette évaluation et sans regarder les prédictions du modèle. **Les deux chiffres doivent figurer dans le
rapport**, avec cette explication. Le sous-ensemble propre est le chiffre qui mesure le modèle.

### Lecture

- **Le modèle ne rate aucune place** (0 oubli) : son rappel reste excellent sur le test propre.
- **Il est un peu moins bon que sur la validation** : 84,1 % d'images au compte exact contre 91,8 %, et
  une MAE environ deux fois plus haute (0,17 et 0,20 contre 0,08 et 0,06). Les erreurs viennent de
  fausses détections et de confusions, pas d'oublis.
- **L'écart vient surtout du parking de 40 places** (groupe 1 de la
  [carte des caméras](camera_split.md)) : 74,3 % de comptes exacts contre 93,3 % sur le grand parking de
  100 places. C'est le même parking où la démonstration comptait une place occupée en trop
  (`docs/demo.md`).
- **Ces chiffres restent ceux de caméras déjà vues à l'entraînement** : le découpage par jour met les
  trois caméras dans les trois lots (voir `docs/camera_split.md`). Ils ne mesurent pas la
  généralisation à un parking nouveau, que le monitoring met en évidence (`docs/monitoring.md`).

## Reproduire

Environnement d'entraînement activé (le `python` du PATH doit être celui de `.venv`) :

```powershell
.\.venv\Scripts\Activate.ps1
python src/models/fetch_champion.py     # exporte le checkpoint du registre vers models/champion.pt
dvc repro evaluate                      # environ 2 minutes sur CPU
dvc metrics show                        # les chiffres du tableau ci-dessus
```

- **`fetch_champion.py`** a besoin des identifiants DagsHub du `.env`. Il exporte le checkpoint de la
  version figée dans `params.yaml` (section `fetch_champion`, version 2), vérifie son empreinte contre
  celle du registre, et ne fait aucune écriture dans le registre. L'empreinte
  `d1f0e97c…657e9` est identique à celle des poids de l'expérience B
  (`reports/experience_b/comptage_resume.json`) : c'est bien le même modèle.
- **`dvc repro evaluate`** lit le lot de test dans `data/processed/split_manifest.csv`, lance le modèle
  et écrit `reports/evaluation_test/` : `comptage.csv`, `comptage_resume.json`, `erreurs_detail.csv`,
  `evaluation_environment.json`, `metrics.json` et des images d'exemples d'erreurs. Ces fichiers restent
  dans Git, ils ne sont pas pris en charge par le cache DVC.
- Pour un GPU, remplacer `--device cpu` par `--device 0` dans `dvc.yaml`.

## La chaîne DVC

`dvc dag` montre la chaîne complète :

```
prepare_split → prepare_yolo → train → evaluate
```

- **`train` est une étape externe**, déclarée avec sa vraie commande
  (`train.py --config configs/train_b.yaml --export-best models/champion.pt`), ses entrées et sa sortie.
  Elle s'exécute sur GPU (Colab, T4), **jamais sur cette machine** : elle est donc marquée
  `frozen: true`, et `dvc repro` ne la relance pas. Son checkpoint est enregistré dans le Model
  Registry, puis `fetch_champion.py` le rapatrie dans `models/champion.pt`. L'option `--export-best` de
  `train.py` copie le meilleur checkpoint vers ce chemin fixe quand l'entraînement se termine ; sans elle
  le comportement du script ne change pas.
- **`evaluate`** dépend de `models/champion.pt`, du protocole fixe, du manifeste et de l'audit des
  journées. Changer l'un d'eux relance l'évaluation, et seulement elle.

## Ce qui a changé dans le code

- `src/analysis/analyze_errors.py` : option `--split` (`valid` par défaut, `test` pour l'évaluation
  finale), `--protocol` (lit les seuils dans le protocole), `--exclude-mislabelled` (ajoute le
  sous-ensemble propre) et `--metrics`. **Sans ces options, le script se comporte et écrit exactement comme
  avant** (un test le vérifie). Le lot test n'est ouvert que si `--split test` est demandé.
- `src/analysis/validation_contract.py` : `verify_contract` accepte `expected_split` (`valid` par défaut)
  pour appliquer les mêmes contrôles à un autre lot. Le comportement par défaut, utilisé par le registre,
  est inchangé.

## Limites

- **Un seul passage.** Le lot de test sert à l'évaluation finale : il ne doit pas guider de réglages.
- **Le sous-ensemble propre est choisi par les labels, pas par le modèle**, mais il reste un choix. Les
  deux chiffres sont donnés pour cette raison.
- **La MAE du comptage** mesure l'écart moyen entre places annotées et prédites par classe ; elle ne dit
  pas si les boîtes sont au bon endroit (voir les erreurs par type).
- Les images du test viennent de deux caméras sur trois : le test ne couvre pas le parking de 28 places.
