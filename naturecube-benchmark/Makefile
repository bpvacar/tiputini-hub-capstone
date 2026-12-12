# naturecube-benchmark
# BirdNET runs with the pilot's venv (Python 3.11 + birdnetlib + the embeddings fix).
PY ?= ../birdnet-amazon-pilot/.venv/bin/python

.PHONY: help all birdnet focal curve curve-date perch curve-perch finetune confusions figure clean-results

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

perch: ## factory Perch 2.0 logits + embeddings (model from kagglehub)
	$(PY) src/run_perch.py

curve-perch: ## both curves on Perch embeddings
	$(PY) src/learning_curve.py --split recorder --model perch
	$(PY) src/learning_curve.py --split date --model perch

finetune: ## BirdNET's last layer fine-tuned: both curves, plus C = 0.01, 0.1, 10 (~1 min)
	$(PY) src/finetune_curve.py --split recorder
	$(PY) src/finetune_curve.py --split date
	for c in 0.01 0.1 10; do \
	  $(PY) src/finetune_curve.py --split recorder --C $$c --out-suffix=-C$$c && \
	  $(PY) src/finetune_curve.py --split date --C $$c --out-suffix=-C$$c || exit 1; done

confusions: ## where BirdNET's top species differs from the verified one (results/confusions.csv)
	$(PY) src/confusions.py

figure: ## Fig. 3 of the report (both curves), Spanish and English, in results/figures
	$(PY) src/figure_curve.py --lang es
	$(PY) src/figure_curve.py --lang en

clean-results: ## delete results/, keep data/
	rm -rf results
