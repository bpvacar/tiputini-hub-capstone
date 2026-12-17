# Root of the capstone repository. Each experiment has its own Makefile (see TUTORIAL.md).
PY ?= birdnet-amazon-pilot/.venv/bin/python

.PHONY: test
test: ## automated tests of the invariants (pytest)
	$(PY) -m pytest -q tests
