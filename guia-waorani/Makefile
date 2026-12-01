# guia-waorani
# BirdNET runs with the pilot's venv (Python 3.11 + birdnetlib + the embeddings fix).
PY ?= ../birdnet-amazon-pilot/.venv/bin/python
LABELS := ../birdnet-amazon-pilot/.venv/lib/python3.11/site-packages/birdnetlib/models/analyzer/BirdNET_GLOBAL_6K_V2.4_Labels.txt
REPORT := --curated all --rules name birdnet --tag relabeled

.PHONY: help all mapping embed curation curves curves-raw

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-11s\033[0m %s\n",$$1,$$2}'

all: curves ## the curves the report cites (~1 min; needs results/embeddings.npz and the NatureCube export)

mapping: ## guide numbers -> BirdNET V2.4 labels (mapping.csv)
	python3 src/map_birdnet.py data/guide_inventory.csv $(LABELS) mapping.csv

embed: ## BirdNET embeddings of every guide file (needs audio/, not versioned)
	$(PY) src/embed_guide.py

curation: ## blind curation flags (curation.csv; needs results/embeddings.npz)
	$(PY) src/curate_guide.py data/guide_inventory.csv curation.csv

curves: ## report runs: curated guide (rules name + birdnet, relabels), both hold-outs
	$(PY) src/curve_with_guide.py --split recorder $(REPORT)
	$(PY) src/curve_with_guide.py --split date $(REPORT)

curves-raw: ## the same curves with the guide as it came, without curation
	$(PY) src/curve_with_guide.py --split recorder
	$(PY) src/curve_with_guide.py --split date
