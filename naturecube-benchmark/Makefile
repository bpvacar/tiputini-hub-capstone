# naturecube-benchmark
# BirdNET runs with the pilot's venv (Python 3.11 + birdnetlib + the embeddings fix).
PY ?= ../birdnet-amazon-pilot/.venv/bin/python

.PHONY: help all birdnet focal curve curve-date clean-results

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

all: birdnet focal curve curve-date ## everything, ~3 min on the Mac

birdnet: ## factory BirdNET scores + embeddings for every clip
	$(PY) src/run_birdnet.py --check

focal: ## candidate focal species table
	$(PY) src/focal_species.py

curve: ## learning curve, one recorder held out (the thesis design)
	$(PY) src/learning_curve.py --split recorder

curve-date: ## learning curve, 10-day blocks held out (sensitivity check)
	$(PY) src/learning_curve.py --split date

clean-results: ## delete results/, keep data/
	rm -rf results
