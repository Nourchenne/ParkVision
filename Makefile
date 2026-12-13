# Raccourcis du projet. Sous Windows sans `make`, lancer directement les commandes indiquées.

.PHONY: all pipeline serve monitoring test

# Tout le pipeline depuis un clone neuf : données, champion, dvc repro, métriques
all: pipeline

pipeline:
	python scripts/pipeline.py

# Application complète (API + interface) : http://127.0.0.1:5173
serve:
	docker compose up --build

# Application + Prometheus (9090) et Grafana (3000)
monitoring:
	docker compose --profile monitoring up --build

test:
	python -m pytest tests/ -q
