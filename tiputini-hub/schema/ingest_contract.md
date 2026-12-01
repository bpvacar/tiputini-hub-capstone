---
tipo: especificacion
version: 0.2
actualizado: 2026-11-30
---

# Contrato de ingesta del hub de Tiputini

El hub es un sistema de informacion geografica que recibe datos de terceros, los
acumula contra una memoria unificada y devuelve listas, mapas e indice de
biodiversidad. El audio es **por donde entra la tesis**, no el alcance del hub.

Este documento dice que significa cada campo. **`schema/hub.sql` es su forma
ejecutable**: crea las siete tablas de `out/hub.sqlite` con sus claves primarias y
foraneas y los valores permitidos de cada enum. `src/normalize.py` crea las cinco
del nucleo desde ese archivo y `pipeline/load_observations.py` llena `detections` y
`annotations`. Los dos terminan con `PRAGMA foreign_key_check` y fallan si una clave
no resuelve.

```bash
make normalize observations        # inventario de TBS -> hub.sqlite, y despues las observaciones
```

## La regla

> **El nucleo no se cablea a audio.**

Si el esquema nace pensado solo en audio, sumar camaras trampa, LiDAR, SAR o
multiespectral despues obliga a rehacerlo. El nucleo son los campos que enlazan
cualquier modalidad; lo especifico de cada una vive en una extension. Lo que dice un
modelo y lo que dice una persona viven en tablas propias, nunca sobre el registro.

```
   sites ◄──── deployments ◄──┐
     ▲                        │
     └──────────────────── records ◄──── record_audio | record_camtrap | (extension futura)
                              ▲  ▲
                 detections ──┘  └── annotations ──► detections (si revisa una deteccion)
```

## Correspondencia con los estandares

La columna **Estandar** da el termino equivalente al exportar. Prefijos: `dwc:`
Darwin Core, `eco:` Humboldt Extension, `dcterms:` los de Dublin Core que usa Audubon Core, `camtrap` Camtrap
DP 1.0 (tabla.campo). Es la misma correspondencia que usa
`pipeline/amazonia_standard.py` para la vista estandarizada de Amazon.ia (Camtrap DP
para fotos; Darwin Core con evento, Humboldt y Audubon Core para audio). Un guion
significa que el estandar no tiene un termino equivalente.

Tipos SQLite: `text`, `real`, `int`. Las fechas son texto ISO 8601 en hora local del
sitio (UTC-5); los booleanos son 0/1. **Oblig.** = `NOT NULL` en `hub.sql`.

## `sites`

Un lugar. **Un sitio sin coordenadas sigue siendo un sitio**: es la unica forma de
correr el hold-out espacial mientras TBS no entregue el GPS de las grabadoras.

| Campo | Tipo | Oblig. | Clave | Estandar | Nota |
|---|---|---|---|---|---|
| `site_id` | text | si | PK | `dwc:locationID`, `camtrap deployments.locationID` | `TBS-<estacion>`, `LIFEPLAN-<grabadora>`, `MECHEROS-<sitio>`, `NATURECUBE-<E1..E6>` |
| `site_label` | text | no | | `dwc:locality`, `camtrap deployments.locationName` | |
| `lat`, `lon` | real | no | | `dwc:decimalLatitude`, `dwc:decimalLongitude` | WGS84; `CHECK` de rango |
| `coord_source` | text | no | | `dwc:georeferenceSources` | de donde salio la coordenada; se audita, no se confia |
| `coord_status` | text | si | | — | `resolved` \| `MISSING` |
| `modalities` | text | no | | — | que entra por ahi, separado por comas |
| `n_records` | int | no | | — | |
| `note` | text | no | | `dwc:locationRemarks` | un sitio que agrupa camaras las lista: `camaras: H1600, H1650, ...` |

## `deployments`

Un dispositivo, en un sitio, durante un intervalo. Es la unidad de esfuerzo de
muestreo, y por lo tanto el denominador de cualquier indice de biodiversidad: sin
horas-grabadora no hay actividad relativa, solo conteos crudos.

| Campo | Tipo | Oblig. | Clave | Estandar | Nota |
|---|---|---|---|---|---|
| `deployment_id` | text | si | PK | `camtrap deployments.deploymentID`, `dwc:parentEventID` | |
| `project` | text | si | | `dwc:datasetName` | |
| `modality` | text | si | | — | `audio` \| `image` \| `video` |
| `device_id` | text | no | | `camtrap deployments.cameraID` | grabadora o camara |
| `site_id` | text | no | FK `sites` | `camtrap deployments.locationID` | |
| `position` | text | no | | `camtrap deployments.habitat` / `deploymentTags` | dosel o sotobosque |
| `start_ts`, `end_ts` | text | no | | `camtrap deploymentStart/End`, `dwc:eventDate` | primer y ultimo archivo: no hay registro de instalacion |
| `n_files`, `bytes` | int | no | | — | |
| `duration_h` | real | no | | `eco:samplingEffortValue` (unidad: horas) | |
| `in_duplicates_folder` | int | no | | — | |
| `source_folder` | text | no | | — | |

## Nucleo: `records`

Una fila por objeto de datos, de cualquier modalidad.

| Campo | Tipo | Oblig. | Clave | Estandar | Nota |
|---|---|---|---|---|---|
| `record_id` | text | si | PK | `camtrap media.mediaID`, `dcterms:identifier` | sha1 de la ruta, 16 hex. Estable entre corridas |
| `source_path` | text | si | | `camtrap media.filePath`, `dcterms:source` | ruta en el repositorio de origen |
| `dataset` | text | no | | `dwc:datasetName` | proyecto o coleccion. 8 754 archivos del inventario no estan en una carpeta de proyecto |
| `modality` | text | si | | `dcterms:type` | `audio` `image` `video` `raster` `vector` `tabular` `document` `other` |
| `media_format` | text | si | | `camtrap media.fileMediatype`, `dcterms:format` | extension normalizada |
| `bytes` | int | si | | — | |
| `content_hash` | text | no | | — | deduplicacion exacta entre copias |
| `lat`, `lon` | real | no | | `dwc:decimalLatitude`, `dwc:decimalLongitude` | **critico**: sin esto no hay mapa ni indice espacial |
| `coord_source` | text | no | | `dwc:georeferenceSources` | |
| `taxon_verbatim` | text | no | | `dwc:verbatimIdentification` | como venia escrito en el origen |
| `taxon` | text | no | | `dwc:scientificName` | nombre aceptado. Es lo que el origen ya traia (nombres de archivo de camaras); los modelos y los anotadores escriben en sus propias tablas |
| `taxon_rank` | text | no | | `dwc:taxonRank` | |
| `taxon_gbif_key` | text | no | | `dwc:taxonID` | backbone de GBIF |
| `taxon_source` | text | no | | `dwc:identificationReferences` | de donde salio la determinacion |
| `taxon_confidence` | text | no | | — | `high` \| `medium` \| `review` \| `unresolved` |
| `is_system_file` | int | si | | — | `._*`, `.DS_Store`, ejecutables |
| `event_time` | text | no | | `camtrap media.timestamp`, `dwc:eventDate` | **critico**: hora local del sitio. Si la fecha es un intervalo, su inicio |
| `time_min`, `time_max` | text | no | | `dwc:eventDate` como intervalo | intervalo donde la captura cae con seguridad. `time_min` vacio: solo se sabe la cota superior (primer retiro de una camara) |
| `time_source` | text | si | | — | `filename` \| `filename_mmdd` \| `exif` \| `path` \| `path_service` \| `inventory_extracted_date` \| `none` |
| `time_precision` | text | no | | — | `second` \| `minute` \| `day` \| `date` \| `month` \| `months` \| `year` \| `years` \| `service` \| `service_open` \| `interval`. `date`: el dia de `extracted_date` del inventario. `interval`: el instante no se conoce dentro de `[time_min, time_max]` (clips de NatureCube dentro de su WAV de 30 min) |
| `time_evidence` | text | no | | — | el pedazo de nombre o de ruta que dio la fecha |
| `time_note` | text | no | | — | `reloj_inconsistente`, `fecha_ambigua_resuelta_por_visita`, `exif_sin_contraste`, ... |
| `exif_agrees` | int | no | | — | si el EXIF coincide (±1 h) con la hora del nombre |
| `exif_time` | text | no | | `camtrap media.exifData` | fecha del EXIF / `IDIT` / `mvhd` leida en el NAS, se haya usado o no |
| `time_trusted` | int | si | | — | fecha leida del grabador o de la ruta, no de `extracted_date` |
| `deployment_id` | text | no | FK `deployments` | `camtrap media.deploymentID`, `dwc:parentEventID` | |
| `site_id` | text | no | FK `sites` | `dwc:locationID` | **critico**: sin esto no hay hold-out espacial |
| `device_id` | text | no | | `camtrap deployments.cameraID` | |
| `is_duplicate` | int | si | | — | copia exacta de otro registro |
| `canonical_record_id` | text | no | FK `records` | — | a que copia apunta |

Los tres campos marcados **critico** deciden si un registro sirve para el diseno
experimental. `out/READINESS.md` reporta su cobertura real. No son `NOT NULL`:
un registro sin ellos se guarda igual y queda fuera del experimento, no del hub.

### Por que `time_source` y `coord_source` son columnas

Porque el valor y su procedencia no valen lo mismo. Un timestamp leido del nombre
de archivo (`20230101_203000.DAT`) es dato del grabador; uno inferido por una
heuristica sobre el nombre de la carpeta es una conjetura. Mezclarlos y despues
hacer un hold-out por fecha es fabricar una particion que no existe. Igual con las
coordenadas: `085_Waypoints.gpx` y "lo dijo alguien en una planilla" no son la
misma evidencia.

## Extension `record_audio`

| Campo | Tipo | Clave | Estandar | Nota |
|---|---|---|---|---|
| `record_id` | text | PK, FK `records` | | |
| `duration_s_inferred` | real | | — | |
| `sample_rate_hz_assumed` | int | | — | |
| `channels_assumed` | int | | — | |
| `bit_depth_assumed` | int | | — | |
| `container` | text | | `dcterms:format` | |

Todo `*_assumed` / `*_inferred` sale de aritmetica sobre el tamano del archivo, no de
leer la cabecera. Se confirma con `soxi` sobre una muestra y recien ahi se cita.

## Extension `record_camtrap`

| Campo | Tipo | Clave | Estandar | Nota |
|---|---|---|---|---|
| `record_id` | text | PK, FK `records` | `camtrap media.mediaID` | |
| `camera_id` | text | | `camtrap deployments.cameraID` | |
| `zone` | text | | `camtrap deployments.habitat` | `canopy` \| `understory` |
| `sequence_number` | text | | `camtrap observations.eventID` | secuencia de disparo |
| `equipment` | text | | `camtrap deployments.cameraModel` | |

## `detections`: lo que dijo un modelo

Una fila por prediccion. **Nunca se escribe sobre `records.taxon`**: el error del
clasificador tiene que quedar rastreable hasta el indicador; si se pisa el dato
observado con la prediccion, se pierde justo lo que la tesis quiere medir.

| Campo | Tipo | Oblig. | Clave | Estandar | Nota |
|---|---|---|---|---|---|
| `detection_id` | text | si | PK | `camtrap observations.observationID` | sha1 de registro, modelo, ventana y etiqueta |
| `record_id` | text | si | FK `records` | `camtrap observations.mediaID` | |
| `model` | text | si | | `camtrap observations.classifiedBy`, `dwc:identifiedBy` | `BirdNET V2.4`, `Perch 2.0`; `classificationMethod = machine` |
| `run` | text | no | | — | donde esta la configuracion de la corrida |
| `start_s`, `end_s` | real | no | | — | ventana dentro del registro; vacias: el registro entero |
| `taxon` | text | no | | `dwc:scientificName` | |
| `taxon_verbatim` | text | si | | `dwc:verbatimIdentification` | la etiqueta del modelo tal cual |
| `confidence` | real | no | | `camtrap observations.classificationProbability` | entre 0 y 1 |
| `detected_at` | text | no | | `camtrap observations.classificationTimestamp` | |
| `source` | text | si | | — | quien la corrio: este hub o un aportante |

## `annotations`: lo que dijo una persona

Una grabacion tiene N anotaciones y M detecciones, y ninguna es propiedad del
archivo. Cuando la anotacion revisa una deteccion (confirmarla o rechazarla), apunta
a ella; una anotacion hecha desde cero, como la del conjunto de prueba en Label
Studio, no apunta a ninguna.

| Campo | Tipo | Oblig. | Clave | Estandar | Nota |
|---|---|---|---|---|---|
| `annotation_id` | text | si | PK | `camtrap observations.observationID` | |
| `record_id` | text | si | FK `records` | `camtrap observations.mediaID` | |
| `detection_id` | text | no | FK `detections` | — | la deteccion revisada, si la hay |
| `start_s`, `end_s` | real | no | | — | vacias: el registro entero |
| `taxon` | text | si | | `dwc:scientificName` | |
| `status` | text | si | | `dwc:occurrenceStatus` | `present` \| `absent` \| `uncertain`; `classificationMethod = human` |
| `annotator` | text | si | | `dwc:identifiedBy`, `camtrap observations.classifiedBy` | |
| `annotated_at` | text | no | | `dwc:dateIdentified`, `camtrap classificationTimestamp` | |
| `protocol` | text | si | | `eco:protocolNames` | que se le pidio al anotador |
| `source` | text | si | | — | dataset con el que llego |

Una deteccion rechazada es una anotacion `absent` del taxon que el modelo propuso:
dice que **esa especie** no esta en el clip, no que el clip no tenga aves.

## Lo que hay hoy (30 nov 2026)

| Tabla | Filas | De donde |
|---|---|---|
| `sites` | 48 | 42 del inventario de TBS (9 estaciones de camara sin coordenadas) + 6 grabadoras de NatureCube |
| `deployments` | 185 | 179 + 6 |
| `records` | 427 390 | 424 470 archivos del Dropbox de TBS + 2 920 clips de NatureCube |
| `detections` | 56 399 | BirdNET V2.4 sobre la muestra de 576 clips del E1 (53 479, umbral 0.03) + Perch 2.0 de NatureCube (2 920) |
| `annotations` | 1 453 | revision del Sound Forest Lab: 1 322 confirmadas (152 especies) y 131 rechazadas |

Desde la base salen las cifras del informe: la Tabla IV (1 007 detecciones de
BirdNET con confianza de al menos 0.5, 49 especies) y las 1 322 confirmaciones de
152 especies.

## Lo que este contrato todavia no cubre

- **El conjunto de prueba.** Su anotacion entrara en `annotations` con
  `detection_id` vacio y un protocolo de presencia o ausencia de cada especie
  audible en el clip completo.
- **Licencia y embargo por dataset.** Terceros van a subir datos con condiciones
  (NatureCube es copropiedad de TBS y de quienes lo recolectaron; la guia waorani
  no tiene licencia documentada). Hace falta una tabla `datasets` con licencia,
  titular, condiciones de cita y embargo, y que `records.dataset` sea su clave.
- **Varios taxones por registro de camara.** `records.taxon` guarda uno solo, el
  que trae el nombre del archivo; las fotos con dos especies necesitan pasar esa
  determinacion a `annotations`.
