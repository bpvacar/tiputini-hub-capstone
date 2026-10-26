# birdnet-amazon-pilot
PY := .venv/bin/python

.PHONY: help all birdnet evaluate conditions embeddings local curve report clean-results figures

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-14s\033[0m %s\n",$$1,$$2}'

all: birdnet conditions evaluate embeddings local curve report ## pipeline completo

birdnet: ## Exp 1 — corre BirdNET sobre todo el dataset
	$(PY) src/run_birdnet.py --overwrite

conditions: ## etiquetas heuristicas de condicion acustica
	$(PY) scripts/annotate_conditions.py

evaluate: ## Exp 1-4 — metricas, umbrales, especies, condiciones
	$(PY) src/evaluate_birdnet.py --condition-col condition_auto

embeddings: ## Exp 5a — extrae embeddings de 1024-d
	$(PY) src/extract_embeddings.py --overwrite

local: ## Exp 5b — clasificador local + comparacion
	$(PY) src/train_local_classifier.py

curve: ## Exp 6 — curva de aprendizaje
	$(PY) src/learning_curve.py

report: ## PILOT_RESULTS.md + tabla resumen
	$(PY) src/report.py

figures: ## abre la carpeta de figuras (macOS)
	open results/figures

clean-results: ## borra resultados, conserva data/
	rm -rf results/predictions/* results/metrics/* results/figures/* results/PILOT_RESULTS.md
