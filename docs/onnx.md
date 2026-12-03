# Export ONNX du champion et benchmark ONNX Runtime

Le champion (ParkVision-Detector version 2, YOLOv8s) a été exporté au format ONNX et sa latence
mesurée avec ONNX Runtime, face à PyTorch. Le script
[`src/models/export_onnx.py`](../src/models/export_onnx.py) existait déjà avec ses tests ; il n'avait
jamais été lancé sur le champion. Ce document donne la commande, les résultats et ce qu'ils disent.

## Ce qui a été produit

Dans [`reports/onnx/`](../reports/onnx/) :

| Fichier | Contenu |
|---|---|
| `champion.onnx` | modèle exporté, entrée fixe 640 x 640, 42,7 Mo |
| `benchmark_threads6.json` | latences, comparaison des détections et environnement, 6 threads |
| `benchmark_threads1.json` | les mêmes mesures avec 1 thread |
| `benchmark_rect_384x640.json` | mesures avec un export à l'entrée rectangulaire 384 x 640 |

Empreintes SHA-256 : `champion.pt` (le checkpoint de la version 2 du registre, identique aux poids de
l'expérience B) `d1f0e97c…657e9` ; `champion.onnx` `6b54751a…46dcb`.

## Reproduire

Environnement d'entraînement activé, `models/champion.pt` présent (`python src/models/fetch_champion.py`
avec vos identifiants DagsHub) :

```powershell
python -m src.models.export_onnx `
  --checkpoint models/champion.pt `
  --image reports/demo/images/2012-09-14_09_31_12_jpg.rf.e373f1b3a3d68d514aa1dbcba595b031.jpg `
  --output reports/onnx/champion.onnx `
  --runs 50 --full --threads 6 --compare-count 20 `
  --report reports/onnx/benchmark_threads6.json
```

- `--full` ajoute les paires comparables (voir ci-dessous) ; `--threads N` fixe les threads CPU des deux
  mesures du réseau seul ; `--compare-count N` vérifie que les deux moteurs détectent les mêmes places
  sur N images du lot de test ; `--export-imgsz 384 640` exporte avec une entrée rectangulaire.
- Sans ces options, le script se comporte comme avant. Les paquets `onnx==1.17.0` et
  `onnxruntime==1.19.0` sont dans `requirements-training.txt`, ainsi que `onnxslim`, que l'export
  d'ultralytics installe de lui-même.

## Résultats

Machine : processeur AMD (6 cœurs, 12 threads logiques), Windows 11, **CPU seulement**, Python 3.12.10,
PyTorch 2.15 (CPU), ONNX Runtime 1.19.0, ultralytics 8.4.201. Une image du lot de test (parking de 100
places), 1 passe d'échauffement puis 50 passes mesurées. Les latences varient d'environ 10 % d'une
exécution à l'autre.

### Le réseau seul, avec les mêmes ressources (le chiffre comparable)

| Threads | PyTorch | ONNX Runtime | Gain ONNX Runtime |
|---|---|---|---|
| 1 | 488,2 ms | **349,7 ms** | **x 1,40** |
| 6 | 193,4 ms | **147,8 ms** | **x 1,31** |

Sur la même entrée 640 x 640 et avec le même nombre de threads, ONNX Runtime exécute le réseau
**environ 30 à 40 % plus vite**.

### De bout en bout avec ultralytics (prétraitement, réseau, suppression des non-maximaux)

| Export ONNX | PyTorch | ONNX Runtime | Gain |
|---|---|---|---|
| Entrée carrée 640 x 640 (export par défaut) | 99,5 ms | 159,4 ms | **x 0,62** (plus lent) |
| Entrée rectangulaire 384 x 640 | 97,6 ms | 96,0 ms | x 1,02 (parité) |

Un export plus lent n'est pas un défaut d'ONNX Runtime : PyTorch traite les images 16:9 de PKLot en
**384 x 640** (inférence rectangulaire d'ultralytics), alors que l'export par défaut a une entrée fixe
640 x 640, soit 40 % de pixels en plus. Sur PyTorch seul, passer de 640 x 640 à 384 x 640 fait déjà
baisser le réseau de 200 ms à 124 ms. Avec un export à l'entrée 384 x 640, on retrouve la parité de bout
en bout. Le gain du réseau (x 1,48 dans cette configuration) est alors absorbé par le prétraitement et la
suppression des non-maximaux, qui restent en Python.

**Conclusion honnête : ONNX Runtime accélère le réseau d'environ 1,3 à 1,5 fois sur CPU, mais ce gain ne
se voit pas dans la latence de bout en bout d'ultralytics.** Pour en profiter, il faudrait que le
prétraitement et la suppression des non-maximaux soient aussi légers (c'est la seconde partie du plan,
non réalisée, voir plus bas).

### Mêmes détections ?

Sur 20 images du lot de test réparties sur toute la liste, au seuil 0,25, NMS 0,7 (le protocole
d'évaluation) :

| Export | Images au même compte (libres, occupées) | Écart maximal |
|---|---|---|
| 640 x 640 | 18 sur 20 (90 %) | 1 place |
| 384 x 640 | **20 sur 20 (100 %)** | 0 |

Avec l'entrée carrée, deux images diffèrent d'une place : le cadrage de l'image n'est pas le même
qu'avec PyTorch, donc les prédictions limites changent. Avec l'entrée rectangulaire, qui reproduit celle
de PyTorch, les comptes sont identiques sur les 20 images.

## Limites

- **Une image, une machine, un processeur** : les latences ne sont pas celles d'un serveur sous charge ni
  d'un GPU, et elles bougent d'environ 10 % d'une exécution à l'autre.
- **La parité des détections est vérifiée sur 20 images** (comptes uniquement), pas sur le lot de test
  entier : le mAP du modèle ONNX n'a pas été mesuré.
- **L'étape ONNX n'est pas branchée sur l'API** : `src/api` continue d'utiliser le champion PyTorch
  du registre. Un chemin d'inférence ONNX derrière une variable d'environnement, désactivé par défaut,
  est possible (ultralytics sait charger un fichier `.onnx` et ONNX Runtime exécute le modèle en dessous),
  mais ce n'est pas fait ici.
- `champion.onnx` est un fichier de 42,7 Mo dans Git. Le modèle exporté en 384 x 640 n'est pas versionné
  (autant de place pour le même poids) : seul son résultat l'est.
