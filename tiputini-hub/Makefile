PY ?= ../birdnet-amazon-pilot/.venv/bin/python
export PYTHONPATH := src

.PHONY: help all normalize observations readiness frame demo table screenshot clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "};{printf "  \033[36m%-12s\033[0m %s\n",$$1,$$2}'

all: normalize observations readiness frame ## pipeline completo de ingesta

normalize: ## CSV del Dropbox -> out/hub.sqlite (schema/hub.sql) + parquet + geojson
	$(PY) src/normalize.py

observations: ## detections + annotations: BirdNET (E1 sample) and NatureCube (Perch 2.0 + review)
	$(PY) pipeline/load_observations.py

readiness: ## out/READINESS.md — que sirve y que falta
	$(PY) src/readiness.py

frame: ## marco de muestreo + lista de descarga piloto
	$(PY) pipeline/sampling_frame.py

clean: ## borra las salidas derivadas (no toca el CSV de entrada)
	rm -rf out/*.parquet out/*.sqlite out/*.geojson out/*.csv out/READINESS.md out/birdnet .cache

demo: ## out/demo/index.html — mapa, especies por sitio e indicador (python3 -m http.server -d out/demo)
	../birdnet-amazon-pilot/.venv/bin/python pipeline/hub_demo.py

table: ## out/birdnet/table_by_band.csv — Table IV (detections by time of day, 576 clips)
	../birdnet-amazon-pilot/.venv/bin/python pipeline/table_by_band.py

screenshot: ## out/demo/hub_demo.png — Fig. 7 of the report (Playwright + headless Chromium; after make demo)
	../birdnet-amazon-pilot/.venv/bin/python pipeline/demo_screenshot.py
