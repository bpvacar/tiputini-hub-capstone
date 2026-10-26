# birdnet-amazon-pilot

Pilot ejecutable para la pregunta de tesis sobre monitoreo acustico pasivo (PAM)
en Tiputini / Yasuni:

> **Para aves amazonicas y neotropicales, conviene mas BirdNET off-the-shelf o
> un clasificador adaptado localmente, y bajo que condiciones gana cada uno?**

La revision de literatura (`../pregunta1_tiputiniHUB.md`) encontro que **no
existe** un estudio revisado por pares que haga la comparacion limpia en el
Neotropico. Este repo no llena ese hueco: construye y valida la **maquinaria
experimental** que lo llenaria, y la corre sobre un dataset pequeno para ver
que numeros produce y donde se rompe.

Los tres modelos del diseno de tesis, aqui en version pilot:

| Modelo | Rol | Estado |
|---|---|---|
| BirdNET off-the-shelf | baseline sin entrenamiento local | implementado |
| Embeddings BirdNET congelados + cabeza lineal | modelo experimental principal | implementado |
| CNN pequena desde cero | baseline mecanistico opcional | **fuera de alcance** a proposito |

---

## Que se encontro (resumen)

Numeros reales de la corrida incluida — 113 grabaciones, 6 especies, 106 min de
audio. El detalle y las advertencias estan en
[`results/PILOT_RESULTS.md`](results/PILOT_RESULTS.md).

| | |
|---|---|
| BirdNET macro F1 (presence, tau=0.25) | **0.867** |
| Peor especie | *Cacicus cela* — F1 0.50, **recall 0.33** con precision 1.00 |
| F1 audio limpio vs insectos vs lluvia | **0.91 / 0.69 / 0.42** (n=41/26/8) |
| Mejor clasificador local | Logistic Regression sobre embeddings, macro F1 **0.921** |
| Ventaja local (mismo espacio de etiquetas) | **+0.064** macro F1, con IC solapados |
| Cruce estimado | **~5 grabaciones etiquetadas por especie** |

**Ninguno de estos numeros es un benchmark de Yasuni.** Ver
[Limitaciones](#limitaciones-de-interpretacion) antes de ponerlos en una slide
sin contexto.

---

## Setup

Requiere **Python 3.11**. No sirve 3.14: a agosto de 2026 no hay wheels de
TensorFlow ni de LiteRT para esa version.

```bash
cd birdnet-amazon-pilot

# macOS con pyenv (probado en 3.11.9, Apple Silicon)
pyenv install 3.11.9
~/.pyenv/versions/3.11.9/bin/python -m venv .venv

# Linux / Colab
python3.11 -m venv .venv

source .venv/bin/activate
pip install -r requirements.txt
```

No hay que descargar el modelo: `birdnetlib` empaqueta los pesos oficiales de
**BirdNET-Analyzer V2.4** (`BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite`, 6522
clases). Todo corre en CPU.

Comprobacion rapida:

```bash
python -c "from birdnetlib.analyzer import Analyzer; a=Analyzer(); print(len(a.labels),'clases')"
```

### Sobre los embeddings y TensorFlow >= 2.16

`birdnetlib` 0.18.1 tiene los embeddings rotos en TensorFlow moderno: lee el
tensor de features con `get_tensor()`, pero desde TF 2.20 el interprete TFLite
descarta los tensores intermedios y lanza
`ValueError: Tensor data is null`.

`src/birdnet_backend.py` lo arregla con una subclase de seis lineas que
construye el interprete con `experimental_preserve_all_tensors=True`. Se sigue
usando el mismo `.tflite` oficial y el mismo preprocesamiento de birdnetlib; lo
unico que cambia es que la capa de 1024 features queda accesible. En este
equipo esa capa es el tensor 545, de forma `(1, 1024)`.

---

## Preparacion del dataset

### Opcion A — carpetas por especie

```text
data/
  raw/
    Tinamus_major/
      recording_001.wav
      recording_002.wav
    Ramphastos_tucanus/
      recording_003.wav
```

El nombre de la carpeta es la especie (guiones bajos -> espacios). Formatos
aceptados: `.wav .mp3 .flac .ogg .m4a`. Genera el CSV con:

```bash
python -c "import sys;sys.path.insert(0,'src');from dataset import build_metadata_from_raw;build_metadata_from_raw()"
```

### Opcion B — `data/metadata.csv`

Si el CSV existe, manda el CSV.

```csv
recording_id,audio_path,species,site,date,condition
001,data/raw/Tinamus_major/001.wav,Tinamus major,Tiputini,2026-08-01,clean
002,data/raw/Tinamus_major/002.wav,Tinamus major,Tiputini,2026-08-01,insects
```

| Campo | Obligatorio | Para que sirve |
|---|---|---|
| `recording_id` | **si** | identificador unico; es la unidad de agrupado por defecto |
| `audio_path` | **si** | relativo a la raiz del repo, o absoluto |
| `species` | **si** | nombre cientifico, tal cual `Genero especie` |
| `site` | no | agrupado por sitio |
| `date` | no | agrupado por sesion; tambien habilita el filtro estacional de BirdNET |
| `condition` | no | habilita el Experimento 4 (`clean`, `insects`, `rain`, `overlap`, `dawn_chorus`) |
| `observer` | no | agrupado por persona/equipo — el mas estricto disponible aqui |
| `lat`, `lon` | no | habilitan `--use-location` |

### Opcion C — descargar audio con licencia abierta

```bash
python scripts/fetch_xenocanto.py --max-per-species 20
```

Por defecto usa **iNaturalist** (sin API key), research-grade, solo licencias
Creative Commons, restringido a un bounding box amazonico. Escribe
`data/metadata.csv` y `data/ATTRIBUTION.csv`.

Xeno-canto tambien esta soportado, pero **su API v2 fue retirada** y la v3 exige
una key gratuita ligada a una cuenta:

```bash
python scripts/fetch_xenocanto.py --backend xenocanto --xc-key TU_KEY --country Ecuador
```

Se eligio iNaturalist como default por una razon metodologica, no solo de
comodidad: BirdNET se entreno con Xeno-canto y Macaulay, asi que evaluarlo
sobre Xeno-canto arriesga **leakage de preentrenamiento**. iNaturalist es un
corpus mayormente distinto. A cambio su audio es mas ruidoso — lo cual, para
esta pregunta, se parece mas a un soundscape real.

---

## Regla metodologica central: nada de leakage

BirdNET se evalua por grabacion, pero el clasificador local se entrena sobre
**ventanas de 3 s** sacadas de esas grabaciones. Dos ventanas de la misma
grabacion comparten individuo, microfono, distancia y fondo acustico: son
casi-duplicados. Repartirlas entre train y test hace que el modelo aprenda *esa
grabacion* en vez de *esa especie*, y el F1 sube de mentira.

Por eso:

* **Todos los splits son agrupados.** Nunca un split aleatorio por ventana.
* El grupo primario es `recording_id`.
* Se corre ademas un **chequeo de robustez agrupando por `observer`**, que deja
  fuera recordistas completos. Si la ventaja del modelo local viniera de
  reconocer al recordista o su equipo, ahi deberia desaparecer. (En esta corrida
  no desaparece: 0.884–0.940 segun el modelo.)
* Se usa `StratifiedGroupKFold`, no `GroupShuffleSplit` a secas. `GroupShuffleSplit`
  reparte el 30% de los *grupos*, no de las filas; con grupos desiguales (aqui un
  recordista aporta 40 de 113 grabaciones) puede dejar un test mas grande que el
  train y alguna especie con n=1. `src/dataset.py` busca varios candidatos y
  elige el que mantiene todas las especies a ambos lados con un minimo por clase.
* La evaluacion es **por grabacion** en los dos modelos: el clasificador local
  predice por ventana y se promedian sus probabilidades dentro de la grabacion.

El split efectivo se imprime al correr y queda escrito en
`results/metrics/local_classifier_config.json` y en `PILOT_RESULTS.md`.

---

## Correr los experimentos

Todo de una vez:

```bash
make all
```

O paso a paso:

### 1. BirdNET off-the-shelf

```bash
python src/run_birdnet.py --overwrite
```

Guarda las detecciones **crudas** con `min_conf=0.03`. Ese es el umbral de
*almacenamiento*, no el de evaluacion — asi el barrido de umbrales no obliga a
volver a correr el modelo. Se conservan todas las especies por ventana, no solo
el top-1.

Opciones utiles: `--use-location` (activa el filtro geografico/estacional, que
por defecto esta **apagado** porque el meta-model puede suprimir especies
amazonicas validas), `--overlap 2.0`, `--sensitivity`, `--limit N`.

Salidas: `results/predictions/birdnet_detections.csv`,
`birdnet_recordings.csv`, `results/metrics/birdnet_run_config.json`,
`species_coverage.csv`.

### 2-4. Evaluacion, umbrales, especies y condiciones

```bash
python src/evaluate_birdnet.py
python src/evaluate_birdnet.py --threshold 0.5 --thresholds 0.05 0.1 0.25 0.5 0.75 0.9
```

Para el Experimento 4 hacen falta etiquetas de condicion. Si no las anotaste a
mano, hay heuristicas:

```bash
python scripts/annotate_conditions.py
python src/evaluate_birdnet.py --condition-col condition_auto
```

Las heuristicas salen de spectral flatness, energia en 4–11 kHz y su estabilidad
temporal, y el Acoustic Complexity Index, con cortes por percentil dentro del
corpus. **No son anotacion experta** y el reporte lo dice cada vez que las usa.
`overlap` se deriva del ACI y no de las detecciones de BirdNET, para no ser
circular.

### 5. Embeddings + clasificador local

```bash
python src/extract_embeddings.py --overwrite
python src/train_local_classifier.py
```

Entrena `LogisticRegression` y `LinearSVC` sobre los embeddings de 1024-d.
**Sin tuning de hiperparametros**: buscar `C` sobre el test seria seleccionar
sobre el conjunto de evaluacion.

`--max-windows-per-recording` (default 20) topa cuantas ventanas aporta cada
grabacion, repartidas uniformemente a lo largo del archivo. Sin ese tope, en
este corpus seis soundscapes largos de *Lipaugus vociferans* aportan el 74% de
todas las ventanas y el modelo aprende esos archivos.

### 6. Curva de aprendizaje

```bash
python src/learning_curve.py --seeds 1 2 3 4 5
```

Test **fijo**; se submuestrea solo el train, a 2/3/5/8/10 grabaciones por
especie (solo los tamanos que el pool soporta para todas las especies), con
5 semillas. Reporta media +- SD y dibuja BirdNET como linea de referencia.

### Reporte

```bash
python src/report.py
```

Escribe `results/PILOT_RESULTS.md` y `results/metrics/summary_table.csv` a
partir de los CSV/JSON existentes. No inventa nada: si un experimento no se
corrio, la seccion lo dice.

---

## Salidas

```text
results/
├── PILOT_RESULTS.md              interpretacion automatica, con advertencias
├── predictions/                  detecciones crudas, embeddings, predicciones
├── metrics/                      todas las tablas en CSV/JSON
└── figures/
    ├── fig1_birdnet_f1_by_species.png       Figura 1
    ├── fig2_threshold_sweep.png             Figura 2
    ├── fig3_f1_by_condition.png             Figura 3
    ├── fig4_model_comparison.png            Figura 4
    ├── fig5_learning_curve.png              Figura 5
    ├── fig_confusion_birdnet_open.png
    ├── fig_confusion_birdnet_restricted.png
    ├── fig_confusion_local.png
    └── fig_confidence_distribution.png
```

Las etiquetas de las figuras van en espanol con terminos tecnicos en ingles.
Para pasarlas a ingles: `LANG = "en"` al inicio de `src/plots.py`.

---

## Los dos protocolos de evaluacion

BirdNET emite varias especies por ventana de 3 s. Hay que colapsar eso a algo
evaluable, y **la regla elegida cambia el numero**. Se implementan dos y no se
tratan como equivalentes.

**`presence`** (el "Modo A" del enunciado) — unidad = par (grabacion, especie).
BirdNET detecta S en r si alguna ventana de r tiene S con confianza >= tau.
De ahi salen TP/FP/FN por especie.

Supuestos que hay que decir en voz alta: cada grabacion tiene **una** especie
focal etiquetada, asi que si una grabacion de A contiene a B de fondo — comun en
un coro amazonico — detectar B cuenta como falso positivo aunque BirdNET tenga
razon. Eso **subestima** la precision. Y solo se evaluan las especies del pilot:
las detecciones de las otras 6516 clases no cuentan como error porque no hay
ground truth para ellas.

**`top1`** — unidad = grabacion, una sola prediccion, para matriz de confusion y
para comparar contra el modelo local. Dos variantes:

* `open` — argmax sobre las 6522 clases. Es el uso **honesto** de BirdNET
  off-the-shelf: no sabe que el problema tiene 6 clases.
* `restricted` — argmax restringido al vocabulario del pilot. Es la unica
  comparacion **justa** contra un clasificador local entrenado sobre esas mismas
  6 clases.

Si ninguna deteccion alcanza tau, la prediccion es `no_detection`: cuenta como
fallo de recall pero no contamina la precision de nadie.

Reportar solo `restricted` inflaria a BirdNET; reportar solo `open` lo
castigaria en una comparacion que el modelo local no enfrenta. Van los dos.

---

## Limitaciones de interpretacion

1. **Muestra pequena.** 113 grabaciones, 6 especies, 37 en el test held-out.
   Los IC bootstrap son anchos y varias comparaciones no se distinguen del ruido
   — incluida la ventaja del modelo local.

2. **Grabaciones focales, no soundscapes.** Este es el sesgo mas importante.
   El corpus es de ciencia ciudadana: alguien apunto un microfono a un ave que
   ya estaba oyendo. Un grabador autonomo en Tiputini produce audio continuo
   donde el ave suele estar lejos, tapada y sin encuadre. Metcalf et al. (2025)
   evaluaron BirdNET contra 14 705 vocalizaciones anotadas por expertos en la
   Amazonia brasilena y obtuvieron PR-AUC de **0.07** y recall medio de
   **0.08 ± 0.09**. **El F1 alto de este pilot mide una tarea mas facil; no
   contradice ese resultado.**

3. **Sesgo del corpus.** iNaturalist y Xeno-canto favorecen especies llamativas,
   sonoras y accesibles, y a individuos que vocalizaban claramente. Nada de eso
   representa la deteccion en un punto de PAM.

4. **Leakage de preentrenamiento.** BirdNET se entreno con Xeno-canto y
   Macaulay. Se eligio iNaturalist para reducir el solape, pero hay gente que
   sube la misma grabacion a varias plataformas: no puede descartarse.

5. **Open-set vs closed-set.** El clasificador local resuelve un problema de 6
   clases; BirdNET, uno de 6522. Por eso se reportan las dos variantes.

6. **Domain shift geografico.** El bounding box cubre la Amazonia occidental y
   central, no Yasuni. Los dialectos regionales de canto son reales y no estan
   controlados.

7. **Un solo split.** Los numeros principales vienen de una particion, mas un
   chequeo de robustez con otro agrupado. Una validacion cruzada agrupada
   completa daria intervalos mas honestos.

8. **Condiciones acusticas heuristicas** cuando se usa `condition_auto`.

**Este pilot no puede establecer el rendimiento de BirdNET en la Amazonia.**
Establece que la maquinaria funciona, que las diferencias entre especies y entre
condiciones son medibles, y que el disenio escala.

---

## Estructura

```text
birdnet-amazon-pilot/
├── README.md
├── requirements.txt
├── Makefile
├── data/
│   ├── raw/<Especie>/*.wav
│   ├── metadata.csv
│   └── ATTRIBUTION.csv
├── src/
│   ├── config.py                 rutas y config congelada de BirdNET
│   ├── birdnet_backend.py        capa fina sobre birdnetlib + fix de embeddings
│   ├── dataset.py                metadata, validacion, splits agrupados
│   ├── run_birdnet.py            Exp 1
│   ├── metrics.py                protocolos de evaluacion y bootstrap
│   ├── evaluate_birdnet.py       Exp 1-4
│   ├── extract_embeddings.py     Exp 5a
│   ├── train_local_classifier.py Exp 5b
│   ├── learning_curve.py         Exp 6
│   ├── plots.py                  figuras
│   └── report.py                 PILOT_RESULTS.md
├── scripts/
│   ├── fetch_xenocanto.py        descarga iNaturalist / Xeno-canto
│   └── annotate_conditions.py    condiciones acusticas heuristicas
├── notebooks/pilot_analysis.ipynb
└── results/
```

## Licencias y atribucion

El audio descargado es Creative Commons. `data/ATTRIBUTION.csv` guarda
recordista, licencia y URL de cada grabacion; hay que citarlos en cualquier uso
publico. Los pesos de BirdNET son de Cornell Lab of Ornithology y Chemnitz
University of Technology (CC BY-NC-SA 4.0): ver la licencia dentro del paquete
`birdnetlib`.
