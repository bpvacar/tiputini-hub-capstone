"""Capa fina sobre birdnetlib (BirdNET-Analyzer V2.4).

Aqui vive TODO el conocimiento sobre la API de BirdNET, para que el resto del
proyecto no dependa de detalles de la libreria.

Dos cosas que arreglamos respecto a birdnetlib 0.18.1 tal como viene:

1. **Embeddings rotos en TensorFlow >= 2.16.** `Analyzer._return_embeddings`
   lee el tensor `output_layer_index - 1` (la capa de 1024 features de
   BirdNET). A partir de TF 2.20 el interprete TFLite descarta los tensores
   intermedios y `get_tensor()` lanza
   `ValueError: Tensor data is null. Run allocate_tensors() first`.
   Se soluciona construyendo el interprete con
   `experimental_preserve_all_tensors=True`. Verificado en este equipo:
   el tensor 545 tiene forma (1, 1024) y es la capa de embeddings.

2. **num_threads=1 hardcodeado.** En Apple Silicon subirlo acelera bastante.

No reimplementamos BirdNET: usamos el mismo .tflite oficial
(`BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`) que trae birdnetlib y su mismo
preprocesamiento de audio (resample a 48 kHz, ventanas de 3 s).
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np

# birdnetlib es ruidoso en stdout; no lo silenciamos del todo porque en una
# corrida larga sirve para ver progreso, pero si apagamos los warnings de TF.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from birdnetlib import Recording  # noqa: E402
from birdnetlib.analyzer import Analyzer  # noqa: E402

try:  # tflite viene de tensorflow o de tflite_runtime, igual que en birdnetlib
    from tensorflow import lite as tflite
except ImportError:  # pragma: no cover
    import tflite_runtime.interpreter as tflite

EMBEDDING_DIM = 1024
SAMPLE_SECS = 3.0


class EmbeddingAnalyzer(Analyzer):
    """Analyzer que si puede devolver embeddings en TF >= 2.16.

    Solo cambia como se construye el interprete. Todo lo demas (labels,
    preprocesamiento, ventaneo, `extract_embeddings_for_recording`) es el
    codigo original de birdnetlib.
    """

    def __init__(self, *args, num_threads: int = 4, **kwargs):
        self._num_threads = num_threads
        super().__init__(*args, **kwargs)

    def load_model(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.interpreter = tflite.Interpreter(
                model_path=self.model_path,
                num_threads=self._num_threads,
                experimental_preserve_all_tensors=True,
            )
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.input_layer_index = self.input_details[0]["index"]
        if self.use_custom_classifier:
            self.output_layer_index = self.output_details[0]["index"] - 1
        else:
            self.output_layer_index = self.output_details[0]["index"]


def make_analyzer(for_embeddings: bool = False, num_threads: int = 4) -> Analyzer:
    """Devuelve el Analyzer adecuado.

    `for_embeddings=True` usa preserve_all_tensors, que consume mas memoria;
    por eso no es el default para la pasada de clasificacion.
    """
    if for_embeddings:
        return EmbeddingAnalyzer(num_threads=num_threads)
    return EmbeddingAnalyzer(num_threads=num_threads)  # mismo path, ver nota abajo
    # Nota: usamos EmbeddingAnalyzer en ambos casos para que las detecciones y
    # los embeddings salgan EXACTAMENTE del mismo interprete/configuracion.
    # El costo de memoria medido es despreciable para archivos de PAM (<10 min).


def birdnet_version(analyzer: Analyzer) -> dict:
    """Metadatos del modelo para reportar en el README/resultados."""
    return {
        "model_name": analyzer.model_name,
        "version": analyzer.version,
        "model_file": Path(analyzer.model_path).name,
        "n_labels": len(analyzer.labels),
        "embedding_dim": EMBEDDING_DIM,
        "sample_secs": SAMPLE_SECS,
    }


def birdnet_species_index(analyzer: Analyzer) -> dict[str, str]:
    """Mapa nombre_cientifico(lower) -> label completo de BirdNET."""
    index = {}
    for label in analyzer.labels:
        sci = label.split("_")[0]
        index[sci.strip().lower()] = label
    return index


def species_in_birdnet(analyzer: Analyzer, species: str) -> str | None:
    """Devuelve el label de BirdNET para una especie, o None si no existe.

    Que una especie NO este en BirdNET es un resultado, no un error: significa
    que el modelo off-the-shelf estructuralmente no puede acertarla.
    """
    return birdnet_species_index(analyzer).get(species.strip().lower())


def analyze_file(analyzer, path, min_conf=0.03, lat=None, lon=None, date=None,
                 week_48=-1, sensitivity=1.0, overlap=0.0):
    """Corre BirdNET sobre un archivo y devuelve (detections, duration).

    Conserva TODAS las detecciones por ventana de 3 s por encima de `min_conf`
    (birdnetlib guarda la lista completa ordenada, no solo el top-1).
    """
    kwargs = dict(min_conf=min_conf, sensitivity=sensitivity, overlap=overlap)
    if lat is not None and lon is not None:
        kwargs.update(lat=lat, lon=lon)
    if date is not None:
        kwargs["date"] = date
    elif week_48 and week_48 != -1:
        kwargs["week_48"] = week_48
    rec = Recording(analyzer, str(path), **kwargs)
    rec.analyze()
    return rec.detections, rec.duration


def embed_file(analyzer, path, overlap=0.0):
    """Extrae embeddings BirdNET (1024-d) por ventana de 3 s.

    Devuelve lista de dicts: {start_time, end_time, embeddings}.
    """
    rec = Recording(analyzer, str(path), min_conf=0.99, overlap=overlap)
    rec.extract_embeddings()
    return rec.embeddings
