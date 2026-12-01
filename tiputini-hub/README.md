# tiputini-hub

Ingesta del hub de biodiversidad de Tiputini y marco de muestreo del experimento
de BirdNET. Es la mitad "hub" de la [[Tesis]] y el paso previo a la mitad
"clasificador".

Entrada unica: `../tbs-dropbox-full-inventory-enriched-2026-09-02.csv`, el
inventario del Dropbox de TBS (427 669 filas, 4.1 TB, 424 470 archivos). Es
**solo lectura**: no se reescribe ni se mueve.

## Que hace

```
CSV del Dropbox ──► src/normalize.py ──► out/hub.sqlite  (+ parquet, geojson)
                                          sites · deployments · records
                                          record_audio · record_camtrap
                            │
                            ├──► src/readiness.py        ──► out/READINESS.md
                            └──► pipeline/sampling_frame.py ──► out/frame_audio.parquet
                                                                out/pull_list.csv
                                                                    │
                                        pipeline/run_birdnet_tbs.py ┘
                                                     └──► out/birdnet/detections.csv
                                                          out/birdnet/embeddings.npz
```

**Segunda entrada, opcional:** `../tbs-exif-nas-AAAA-MM-DD.tsv.gz`, la fecha EXIF
de cada foto y video, leida en la copia del Dropbox que esta en `h200:/NAS`.
`normalize.py` toma la mas nueva si existe. Se regenera con:

```bash
ssh h200 'python3 - --root /NAS' < pipeline/exif_nas.py | gzip > ../tbs-exif-nas-$(date +%F).tsv.gz
```

Solo lee (abre en modo lectura y usa `pread`); no escribe nada en la H200. La del
29 sep 2026 cubre el 98.4 % de las fotos y videos del inventario: la conexion se
corto al final y faltaron `MULTIMEDIA`, `Tiputini_dron` y lo que viene despues de
`Respaldos varios`. Para completarla, correrla con `--dirs` sobre esas carpetas y
concatenar.

La fecha de captura (`src/capture_time.py`) es un intervalo `[time_min, time_max]`
con su resolucion en `time_precision`. Prioridad: hora en el nombre de archivo >
EXIF > carpeta (fecha, retiro de tarjeta, mes, año). Las reglas, y como se
verifico cada convencion ambigua, estan en el docstring del modulo.

El contrato de las tablas esta en [`schema/ingest_contract.md`](schema/ingest_contract.md).
La regla de fondo: **el nucleo no se cablea a audio**.

## Uso

```bash
pip install -r requirements.txt
make all          # normaliza, reporta aptitud y arma el marco de muestreo
```

BirdNET corre con el venv del pilot (Python 3.11 + birdnetlib), no con este:

```bash
PILOT=~/USFQ/tesis/birdnet-amazon-pilot/.venv/bin/python

# 1. verificar que las rutas del Dropbox resuelven bajo la raiz local
$PILOT pipeline/run_birdnet_tbs.py --root /mnt/tbs-dropbox --dry-run

# 2. correr sobre el subconjunto piloto (572 clips, 9.5 h, 3.3 GB)
$PILOT pipeline/run_birdnet_tbs.py --root /mnt/tbs-dropbox --embeddings
```

`--root` es el directorio que **contiene** `INVESTIGACIÓN TBS/`, o cualquier carpeta
donde los archivos esten bajo `<deployment>/<archivo>`. La corrida es reanudable: se
salta los `record_id` que ya estan en `out/birdnet/clips.csv` como `ok` o
`skipped_sr`; los `error` se reintentan.

## Lo que hay, en una tabla

| | |
|---|---|
| Audio LIFEPLAN (AudioMoth, TBS) | 71 987 clips · 3 052 h · 1.05 TB · 11 grabadoras · sep 2022 – mar 2023 |
| Audio Mecheros (ARU, Herrera) | 1 085 clips · 179 h · 62 GB · **6 sitios x 9 ARUs** · jun 2024 – jul 2025 |
| Camaras trampa | 230 556 archivos · 1.03 TB · 2008–2026 · 31 432 con taxon |
| Puntos GPS resueltos | 17 |
| Coordenadas de grabadoras acusticas | **0** |
| Anotaciones acusticas expertas | **0** |

Los dos ceros son el estado del proyecto, no un bug del pipeline. Estan
desarrollados en [`out/READINESS.md`](out/READINESS.md), que es el documento
para pedirle cosas a TBS.

## Decisiones que ya estan tomadas aqui

- **Los `.DAT` de LIFEPLAN no son WAV** (corregido el 23 sep 2026; antes decia que
  si). Header propio de 432 B con magic `LIFEPLAN`, y el audio es PCM int16 LE mono
  **ofuscado con XOR 0x55 byte a byte**. `src/lifeplan_dat.py` lee el header (hora
  UTC, device, ganancia, bateria, temperatura) y decodifica a WAV por bloques; el
  runner decodifica cada clip a un WAV temporal, lo analiza y lo borra.
  `check_key()` verifica la clave en cada archivo antes de decodificar.
- **Los `...T.DAT` son otro canal.** Disparo por umbral, casi seguro los 384 kHz
  del `opportunisticSettings` (murcielagos): 138 240 488 B = 180 s a 384 kHz, y 7
  de esos + uno truncado suman 1 GiB por noche, que es el `maximumTotalFileSize`.
  El inventario los cuenta como 24 min a 48 kHz, lo que infla las horas de audio
  de aves. El runner lee el sample rate del header y los salta (`skipped_sr`).
  <!-- verificar con `lifeplan_dat.py --info` sobre un T.DAT real -->

## Muestra del Entregable 1

`out/e1_sample.csv` (sale de `make frame`): un dia local completo, el 5 oct 2022,
de las cuatro grabadoras del lote 20221009. Son 576 clips de 60 s, 3.3 GB y 9.6 h,
con amanecer, dia, atardecer y noche.

Para bajarla desde la web de Dropbox, en cada una de las cuatro carpetas
(`20221009_PBS0W6_A`, `_PGZHGN_A`, `_PU9JWW_A`, `_PWGL5W_A`, dentro de
`LIFEPLAN (Grace R. va revisar)/Lifeplan/Audio recorder/`), se selecciona el rango
`20221005_050000.DAT` → `20221006_045000.DAT` y se descarga. El rango trae ademas
8 archivos `...T.DAT` por grabadora (~1 GB); se pueden deseleccionar o dejar, el
runner los ignora. **Cada ZIP se descomprime en una carpeta con el nombre exacto
del deployment**: el runner busca `<deployment>/<archivo>` en cualquier nivel bajo
`--root`.

```bash
PILOT=~/USFQ/tesis/birdnet-amazon-pilot/.venv/bin/python
$PILOT pipeline/run_birdnet_tbs.py --root ~/tbs-muestra --frame out/e1_sample.csv --dry-run
$PILOT pipeline/run_birdnet_tbs.py --root ~/tbs-muestra --frame out/e1_sample.csv --embeddings
```

Salidas en `out/birdnet/`: `clips.csv` (estado y header de cada clip),
`detections.csv`, `embeddings.npz` y `run_config.json`.
- **Sitio y grabadora del proyecto Mecheros salen de la ruta, no del nombre.** El
  nombre solo los trae en 730 de 1 085 archivos, y con abreviaturas que ni coinciden
  con la carpeta (`HAR` -> `Grabaciones TBS`, `EPF` -> `Grabaciones El Edén`).
- **Los codigos de grabadora se canonizan.** Venian con variantes de OCR y de
  mayusculas (`PBSOW6`/`PBS0W6`/`PBS0WS`/`PB80W6`). Sin canonizar, 11 grabadoras
  se cuentan como 17 y el hold-out por sitio queda contaminado.
- **Hold-out por grabadora y por semana ISO, nunca por clip.** Los folds se fijan
  en `pipeline/sampling_frame.py`, antes de ver un solo resultado.
- **Se guardan detecciones crudas con `min_conf=0.03`.** El umbral se aplica en la
  evaluacion; asi el barrido no obliga a re-correr el modelo. Misma decision que
  el pilot.
- **Sin filtro geografico en BirdNET.** No hay coordenadas de grabadora, y el
  meta-model puede suprimir especies amazonicas validas.

## Tabla IV: detecciones de la muestra por franja

```bash
make table      # -> out/birdnet/table_by_band.csv (umbral 0.5; --threshold para otro)
```

Lee `out/birdnet/clips.csv` y `out/birdnet/detections.csv`, que estan versionados (salen
de `pipeline/run_birdnet_tbs.py` sobre los 576 clips; los embeddings no se versionan). Las
franjas son las de `sampling_frame.py`, en hora local (UTC-5).

## Rutas

Nada apunta a una carpeta personal. Por defecto, el inventario de 242 MB (no versionado) se
busca junto a la raiz del repositorio, y las hojas de coordenadas de sitios estan en
`data/sites/`. Para cambiarlas: `TBS_INVENTORY_CSV`, `HUB_SITES_DIR` y `PILOT_SRC`.

## Demo del HUB

```bash
make demo                                  # -> out/demo/index.html
python3 -m http.server 8765 -d out/demo    # y abrir http://localhost:8765
```

Una sola pagina HTML (Leaflet desde cdnjs; hace falta internet para el mapa) con tres
partes:

- **Mapa** de los sitios con coordenadas: estaciones de camaras trampa de `hub.sqlite` y
  las seis grabadoras de NatureCube (E1-E6). Los sitios sin coordenadas (LIFEPLAN,
  Mecheros y camaras que el inventario no ubica) se listan aparte.
- **Especies por sitio**: en camaras, los taxones de carpetas y nombres de archivo con
  clave GBIF, contados en archivos y no en individuos; en NatureCube, las especies
  verificadas por el Sound Forest Lab, contadas en clips. Los registros traen el codigo
  de camara (`TBS-H1650`) y el sitio los agrupa en su `note`; la demo los une.
- **Indicador parcial** sobre la muestra del E1: riqueza observada R y actividad vocal
  A = minutos con deteccion / minutos grabados, con BirdNET de fabrica sin validar, por
  grabadora, franja del dia y umbral, con filtro opcional por la lista de especies de
  Tiputini (guia waorani + NatureCube). La **correccion por ruido** divide A por el
  cociente actividad estimada / real que BirdNET mostro en
  `../synthetic-soundscapes` a cada SNR; es ilustrativa porque el ruido de estas
  grabadoras no esta medido.

Necesita `out/hub.sqlite`, `out/birdnet/` y `out/e1_sample.csv` (de los pasos de arriba),
los clips de `../naturecube-benchmark/data/` y
`../synthetic-soundscapes/results/eval/indicator_summary.csv`. Sin
`../guia-waorani/mapping.csv` la lista de Tiputini queda solo con NatureCube.

## Ver tambien

`../birdnet-amazon-pilot/` — la maquinaria experimental (curva de aprendizaje,
clasificador sobre embeddings congelados) ya validada sobre 113 grabaciones de
iNaturalist. Este repo le da el corpus real.
