"""Rutas y constantes compartidas del pilot.

Todo el proyecto asume que se ejecuta desde la raiz del repo, pero las rutas se
resuelven de forma absoluta respecto a este archivo para que los scripts
funcionen desde cualquier cwd (incluido el notebook y Colab).
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
METADATA_CSV = DATA_DIR / "metadata.csv"

RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
FIG_DIR = RESULTS_DIR / "figures"
CACHE_DIR = ROOT / ".cache"

for _d in (RAW_DIR, PRED_DIR, METRICS_DIR, FIG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Configuracion BirdNET congelada para el pilot -------------------------
# Se reporta en el README y en PILOT_RESULTS.md. Cambiarla invalida la
# comparabilidad entre corridas.
BIRDNET_CONF = {
    # min_conf bajo a proposito: guardamos TODAS las detecciones y el
    # threshold se aplica despues, en la evaluacion. Asi el sweep de umbral
    # no requiere volver a correr el modelo.
    "min_conf": 0.03,
    # Sin filtro geografico por defecto: filtrar por lat/lon usa el meta-model
    # de BirdNET, que en la Amazonia puede suprimir especies validas. Se puede
    # activar con --lat/--lon para un experimento aparte.
    "lat": None,
    "lon": None,
    "week": None,
    "sensitivity": 1.0,
    "overlap": 0.0,
}

# Umbrales del barrido (Experimento 2)
DEFAULT_THRESHOLDS = [0.1, 0.25, 0.5, 0.75, 0.9]

# Semillas
RANDOM_STATE = 42
LEARNING_CURVE_SEEDS = [1, 2, 3, 4, 5]

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".WAV", ".MP3", ".FLAC"}
