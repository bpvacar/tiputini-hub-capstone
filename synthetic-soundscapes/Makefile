# synthetic-soundscapes
# BirdNET runs with the pilot's venv (Python 3.11 + birdnetlib + the embeddings fix).
PY ?= ../birdnet-amazon-pilot/.venv/bin/python

.PHONY: help all synthetic evaluate figures clean-results

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

all: synthetic evaluate figures ## everything, ~25 min on the Mac

synthetic: ## render the synthetic clips and score them with BirdNET (~20 min)
	$(PY) src/make_synthetic.py

evaluate: ## AP curves, the P* = 0.9 rule and the indicator by noise and by k (~2 min)
	$(PY) src/evaluate.py

figures: ## figures for the report
	$(PY) src/figures.py

clean-results: ## delete results/
	rm -rf results
