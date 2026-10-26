---
tipo: especificacion
version: 0.1
actualizado: 2026-09-04
---

# Contrato de ingesta del hub de Tiputini

El hub es un sistema de informacion geografica que recibe datos de terceros, los
acumula contra una memoria unificada y devuelve listas, mapas e indice de
biodiversidad. El audio es **por donde entra la tesis**, no el alcance del hub.

## La regla

> **El nucleo no se cablea a audio.**

Si el esquema nace pensado solo en audio, sumar camaras trampa, LiDAR, SAR o
multiespectral despues obliga a rehacerlo. El nucleo son los campos que enlazan
cualquier modalidad; lo especifico de cada una vive en una extension.

```
                        ┌──────────────┐
   audio ──┐            │              │
   imagen ─┤            │   records    │  ← nucleo comun, sin saber de modalidad
   video ──┼──────────► │              │
   raster ─┤            └──────┬───────┘
   vector ─┘                   │
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
             record_audio  record_camtrap  (extension futura)
```

## Nucleo: `records`

Una fila por objeto de datos. Cualquier modalidad.

| Campo | Tipo | Obligatorio | Nota |
|---|---|---|---|
| `record_id` | str | si | sha1 de la ruta, 16 hex. Estable entre corridas |
| `source_path` | str | si | ruta en el repositorio de origen |
| `dataset` | str | si | proyecto/coleccion de origen |
| `modality` | enum | si | `audio` `image` `video` `raster` `vector` `tabular` `document` |
| `media_format` | str | si | extension normalizada |
| `bytes` | int | si | |
| `content_hash` | str | no | deduplicacion exacta entre copias |
| `site_id` | str | **critico** | FK a `sites`. Sin esto no hay hold-out espacial |
| `deployment_id` | str | no | FK a `deployments` |
| `device_id` | str | no | grabadora, camara, dron |
| `lat`, `lon` | float | **critico** | WGS84. Sin esto no hay mapa ni indice espacial |
| `coord_source` | str | no | de donde salio la coordenada — se audita, no se confia |
| `event_time` | datetime | **critico** | hora **local del sitio**. Sin esto no hay hold-out temporal. Si la fecha es un intervalo, su inicio |
| `time_min`, `time_max` | datetime | si | intervalo donde la captura cae con seguridad. `time_min` vacio = solo se sabe la cota superior (primer retiro de una camara) |
| `time_source` | enum | si | `filename` \| `filename_mmdd` \| `exif` \| `path` \| `path_service` \| `inventory_extracted_date` \| `none` |
| `time_precision` | enum | si | `second` \| `minute` \| `day` \| `month` \| `months` \| `year` \| `years` \| `service` \| `service_open` |
| `time_evidence` | str | no | el pedazo de nombre o de ruta que dio la fecha |
| `time_note` | str | no | `reloj_inconsistente`, `fecha_ambigua_resuelta_por_visita`, `fecha_ambigua_resuelta_por_convencion`, `exif_sin_contraste`, `exif_contradice_año_de_carpeta`, `exif_fuera_de_intervalo` |
| `exif_time` | datetime | no | fecha del EXIF / `IDIT` / `mvhd` leida en `h200:/NAS` (`pipeline/exif_nas.py`), se haya usado o no |
| `exif_agrees` | bool | no | cuando ya habia hora en el nombre: si el EXIF coincide con ella (±1 h) |
| `time_trusted` | bool | si | fecha leida del grabador o de la ruta, no de `extracted_date`. No dice nada de la resolucion |
| `taxon` | str | no | nombre cientifico aceptado |
| `taxon_verbatim` | str | no | como venia escrito en el origen |
| `taxon_rank`, `taxon_gbif_key` | str | no | |
| `taxon_source` | str | no | de donde salio la determinacion |
| `taxon_confidence` | enum | no | `high` \| `medium` \| `review` \| `unresolved` |
| `is_duplicate` | bool | si | copia exacta de otro registro |
| `canonical_record_id` | str | no | a que copia apunta |
| `is_system_file` | bool | si | `._*`, `.DS_Store`, ejecutables |

Los tres campos marcados **critico** son los que deciden si un registro sirve
para el diseno experimental. `out/READINESS.md` reporta su cobertura real.

### Por que `time_source` y `coord_source` son columnas

Porque el valor y su procedencia no valen lo mismo. Un timestamp leido del nombre
de archivo (`20230101_203000.DAT`) es dato del grabador; uno inferido por una
heuristica sobre el nombre de la carpeta es una conjetura. Mezclarlos y despues
hacer un hold-out por fecha es fabricar una particion que no existe. Igual con
las coordenadas: `085_Waypoints.gpx` y "lo dijo alguien en una planilla" no son
la misma evidencia.

## `sites`

| Campo | Nota |
|---|---|
| `site_id` | `TBS-<sendero><metro>`, `LIFEPLAN-<grabadora>`, `MECHEROS-<sitio>` |
| `lat`, `lon` | pueden ser nulos |
| `coord_status` | `resolved` \| `MISSING` — hoy las 11 grabadoras estan en `MISSING` |
| `modalities` | que entra por ahi |

Un sitio sin coordenadas **sigue siendo un sitio**. Es la unica forma de correr el
hold-out espacial mientras TBS no entregue el GPS de las grabadoras.

## `deployments`

Un dispositivo, en un sitio, durante un intervalo. Es la unidad de esfuerzo de
muestreo, y por lo tanto el denominador de cualquier indice de biodiversidad:
sin horas-grabadora no hay abundancia relativa, solo conteos crudos.

`deployment_id`, `project`, `modality`, `device_id`, `site_id`, `position`,
`start_ts`, `end_ts`, `n_files`, `bytes`, `duration_h`, `source_folder`.

## Extension `record_audio`

`duration_s_inferred`, `sample_rate_hz_assumed`, `channels_assumed`,
`bit_depth_assumed`, `container`.

Todo `*_assumed` / `*_inferred` sale de aritmetica sobre el tamano del archivo,
no de leer la cabecera. Se confirma con `soxi` sobre una muestra y recien ahi se
cita.

## Extension `record_camtrap`

`camera_id`, `zone` (canopy/understory), `sequence_number`, `equipment`.

Alineada con **Camtrap DP**, que es lo que `~/tiputini/json_to_camtrap_dp.py` ya
exporta: es la segunda modalidad natural del hub y no hace falta conseguir datos
nuevos.

## Lo que este contrato todavia no cubre

- **Anotaciones.** No hay tabla de anotaciones porque no llego ninguna anotacion
  acustica. Cuando llegue: `annotations(record_id, start_s, end_s, taxon,
  annotator, protocol, confidence)`, separada de `records` — una grabacion tiene
  N anotaciones y M detecciones, y ninguna es propiedad del archivo.
- **Detecciones del modelo.** Salen a `out/birdnet/detections.csv` y entran al
  hub como una tabla aparte, nunca escribiendo sobre `records.taxon`. El error
  del clasificador tiene que quedar rastreable hasta el indice; si se pisa el
  dato observado con la prediccion, se pierde justo lo que la tesis quiere medir.
- **Licencia y embargo por dataset.** Terceros van a subir datos con condiciones.
