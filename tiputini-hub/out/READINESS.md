---
tipo: reporte
fuente: tbs-dropbox-full-inventory-enriched-2026-09-02.csv
generado_por: tiputini-hub/src/readiness.py
---

# Aptitud del inventario TBS para el hub y para BirdNET

Generado desde el inventario del Dropbox de TBS. **El inventario no es la data**: son rutas, tamanos y hashes. Todo lo que dependa del contenido (sample rate real, especie en la foto) esta marcado como *inferido*.

## 1. Que hay

| Modalidad | Archivos | Volumen |
|---|---:|---:|
| image | 331,594 | 401.6 GB |
| audio | 73,104 | 1.12 TB |
| video | 12,515 | 1.60 TB |
| raster | 2,658 | 183.8 GB |
| tabular | 2,052 | 1.7 GB |
| other | 1,121 | 790.9 GB |
| vector | 593 | 3.4 GB |
| document | 340 | 0.9 GB |
| **total** | **423,977** | **4.10 TB** |

| Proyecto | Archivos | Volumen |
|---|---:|---:|
| Camera Trap Project | 230,556 | 1.03 TB |
| LIFEPLAN Acoustic Monitoring | 164,804 | 1.11 TB |
| Insect Monitoring | 15,824 | 893.9 GB |
| Climate Data | 2,515 | 6.1 GB |
| Flare Project | 1,090 | 62.2 GB |
| Tiputini Data Hub | 498 | 3.2 GB |
| OFFSPRING Project | 174 | 557.4 GB |

## 2. Los tres campos que decide el hold-out

Un registro sirve para el diseno experimental solo si trae **dispositivo**, **sitio con coordenadas** y **timestamp**. Por modalidad:

| Modalidad | n | con dispositivo | con sitio | con **coordenadas** | con fecha | fecha **confiable** |
|---|---:|---:|---:|---:|---:|---:|
| audio | 73,104 | 97% | 97% | 0% | 100% | 100% |
| document | 340 | 0% | 0% | 0% | 94% | 16% |
| image | 331,594 | 3% | 3% | 31% | 100% | 99% |
| other | 1,121 | 0% | 0% | 0% | 96% | 45% |
| raster | 2,658 | 0% | 0% | 0% | 100% | 98% |
| tabular | 2,052 | 1% | 1% | 1% | 100% | 98% |
| vector | 593 | 0% | 0% | 0% | 99% | 24% |
| video | 12,515 | 0% | 0% | 2% | 99% | 71% |

*Fecha confiable* = leida del nombre de archivo o de una carpeta con fecha explicita. Lo que sale solo de `extracted_date` del CSV enriquecido no cuenta; ver seccion 6.

**Audio (73,104 archivos):** dispositivo y timestamp al 97% y 100% — el timestamp sale del **nombre de archivo**, no de una heuristica. Coordenadas: **0**.

> **Este es el bloqueo.** Hay grabadora y hora al segundo, pero ni una sola coordenada de grabadora en todo el inventario. El hold-out **por sitio** es viable usando el codigo de grabadora como sitio; lo que no se puede todavia es ubicar esas grabadoras en el mapa ni cruzarlas con las camaras. Es lo primero que hay que pedir a TBS.

## 3. Audio disponible

- **LIFEPLAN** (AudioMoth, TBS): 71,987 archivos, 3,052 h inferidas, 1.05 TB, 81 deployments, 11 grabadoras, 2022-09-18 -> 2023-03-19.
- **Mecheros** (Herrera, ARU): 1,085 archivos, 178 h, 62.2 GB, 6 sitios x 9 ARUs, 2024-06-27 -> 2025-07-12.
- Carpeta `Duplicados de Audio recorder`: 1,072 archivos (14.4 GB) que ya estan en otro lado. Excluir.

Duracion de los clips (inferida del tamano, PCM 48 kHz/16 bit/mono):

| Duracion | Archivos |
|---:|---:|
| 1 min | 67,434 |
| 24 min | 3,129 |
| 10 min | 1,076 |
| 18 min | 390 |
| 24 min | 58 |
| 720 min | 25 |

> La duracion es **inferida del tamano**, no leida de la cabecera. Confirmar con `soxi` sobre una muestra antes de citarla.

### Grabadoras LIFEPLAN

| Grabadora | Deployments | Archivos | Horas | Primer registro | Ultimo |
|---|---:|---:|---:|---|---|
| AM | 1 | 706 | 62 | 2022-10-02 | 2022-10-09 |
| PBSOW6 | 10 | 7,810 | 309 | 2022-09-18 | 2023-02-05 |
| PC5ZY3 | 8 | 7,655 | 296 | 2022-11-06 | 2023-03-12 |
| PF3FEP | 7 | 9,298 | 387 | 2022-10-30 | 2023-02-05 |
| PGZHGN | 9 | 7,944 | 306 | 2022-09-18 | 2023-03-19 |
| PK9FPK | 8 | 4,742 | 341 | 2022-09-18 | 2023-01-14 |
| PM6MG2 | 7 | 7,175 | 278 | 2022-11-06 | 2023-03-05 |
| PPO742 | 7 | 5,462 | 212 | 2022-10-30 | 2023-01-15 |
| PU9JWW | 8 | 6,522 | 296 | 2022-09-18 | 2023-01-16 |
| PWGL5W | 7 | 6,769 | 261 | 2022-09-18 | 2023-01-08 |
| PZ79MN | 7 | 5,760 | 219 | 2022-11-06 | 2023-03-05 |

Los codigos venian con variantes de OCR y de mayusculas (`PBSOW6`/`PBS0W6`/`PBS0WS`/`PB80W6`, `PPO742`/`PP0742`, `Pz79mn`). `tbs_inventory.RECORDER_ALIASES` los canoniza; sin eso, 11 grabadoras se cuentan como 17 y el hold-out por sitio queda contaminado.

## 4. Camaras trampa — la segunda modalidad del hub

- 230,556 archivos, 1.03 TB, 2004 -> 2026.
- **31,432 con taxon ya resuelto** en el inventario, 96 taxones distintos.
- 103,095 con coordenadas, sobre 17 puntos GPS.
- 42 camaras identificadas (codigo de sendero + metro + A/B), con estrato canopy/understory.

Top taxones:

| Taxon | Registros |
|---|---:|
| *Mazama americana* | 6,078 |
| *Tapirus terrestris* | 4,488 |
| *Pecari tajacu* | 3,434 |
| *Tayassu pecari* | 2,481 |
| *Psittacidae* | 2,034 |
| *Ateles belzebuth* | 1,927 |
| *Psophia crepitans* | 1,782 |
| *Leopardus pardalis* | 1,116 |
| *Cuniculus paca* | 1,049 |
| *Pipile cumanensis* | 921 |
| *Myoprocta pratti* | 643 |
| *Dasyprocta fuliginosa* | 621 |

> Ojo: estas etiquetas salen del **nombre de archivo y de las planillas** (`species_source`), no de una revision experta caja por caja. Son otra cosa que las 10 729 imagenes con especie de los proyectos MATLAB. Antes de usarlas como ground truth hay que ver el solape entre las dos fuentes.

## 5. Duplicados

- 68,341 archivos son copia exacta (mismo `content_hash`) de otro del inventario: **528.2 GB redundantes**.
- Por modalidad: image 57,478, audio 8,536, tabular 1,254, other 452, video 370
- `records.canonical_record_id` apunta a la copia que se conserva. Cualquier conteo o muestreo debe filtrar `is_duplicate == False`.

## 6. `extracted_date` del CSV enriquecido no sirve para fechar

El inventario trae una columna `extracted_date` con la fecha inferida de cada archivo. **Contradice la fecha que esta escrita en la propia ruta en 27 030 de los 27 078 casos donde ambas existen** (99.8 %). Dos modos de fallo, los dos reproducibles:

| Ruta | `extracted_date` dice | Deberia ser |
|---|---|---|
| `Respaldos por meses/2025.09.28/H700V/IMG_0002.AVI` | 2028-09-25 | 2025-09-28 |
| `Respaldos por meses/2026.01/2026.01.10/H700V/IMG_0001.AVI` | 2010-01-26 | 2026-01-10 |
| `WhatsApp Image 2024-02-12 at 20.10.36 (1).jpeg` | 2036-10-20 | 2024-02-12 |

El primero y el segundo permutan los componentes; el tercero lee **la hora** como si fuera la fecha. 2 756 registros quedan fuera de cualquier rango posible (2027, 2028, 2036).

`normalize.py` no la usa como fuente primaria. `capture_time.py` lee la fecha del **nombre de archivo** (reloj del grabador o de la camara) y, si no hay, de la **carpeta**, y guarda un **intervalo** `[time_min, time_max]` con su resolucion en `time_precision`: una carpeta `Pictures 2015` da todo 2015, y la carpeta de retiro de una camara (`P150-A-10-07-10`, `LNUB7P 260323`) da el tramo entre la visita anterior y esa. `extracted_date` queda como ultimo recurso y fuera de `time_trusted`.

Cobertura resultante: 98% de los registros tiene fecha verificable; el audio, 100%. Verificable no es lo mismo que precisa:

| Resolucion | Registros |
|---|---:|
| `second` | 375,360 |
| `minute` | 26,822 |
| `month` | 3,842 |
| `day` | 3,799 |
| `service` | 2,572 |
| `years` | 1,561 |
| `year` | 1,384 |
| `service_open` | 1,100 |

Un hold-out temporal por semana solo puede usar `second`, `minute` y `day`.

> Vale avisarle a quien genero el CSV. El bug afecta a cualquiera que use ese inventario, no solo a esta tesis.

## 7. Que pedirle a TBS

En orden de cuanto desbloquean:

1. **Coordenadas de las 11 grabadoras LIFEPLAN** (`PBSOW6`, `PF3FEP`, `PGZHGN`, `PK9FPK`, `PWGL5W`, `PU9JWW`, `PC5ZY3`, `PM6MG2`, `PZ79MN`, `PPO742`, y el `20221009_AM` sin resolver) + que significa el sufijo `MIDDLE` de `PGZHGN MIDDLE` y `PU9JWW MIDDLE` (estrato vertical?). Sin esto el audio no entra al mapa del hub.
2. **Anotaciones expertas de audio, si existen.** El inventario no tiene ni un archivo de anotacion acustica: ni Raven `.txt` de seleccion, ni Audacity labels, ni una planilla de especies por clip. Si nadie anoto nunca este audio, la curva de aprendizaje hay que construirla anotando, y eso cambia el cronograma.
3. **El protocolo LIFEPLAN de esta estacion**: sample rate y ganancia configuradas, y por que hay tres duraciones de clip (1 min, 24 min, 12 h).
4. **Acceso de lectura al Dropbox** o una copia en el DGX. 1.1 TB de audio no se bajan a un portatil; el pipeline tiene que correr donde vive la data.
5. Las **coordenadas de los 6 sitios Mecheros** (El Eden, Loma del Tigre, San Jacinto, Rio Abajo, ECY y TBS) y que significan los bloques `NPF` y `TRA` de ECY y Rio Abajo. Uno de los seis se llama `TBS`: si de verdad esta en Tiputini, hay audio de 2024-2025 del mismo sitio que LIFEPLAN grabo en 2022-2023, con otro equipo — un contraste de dominio dentro del mismo lugar.
6. Confirmar que `LIFEPLAN (Grace R. va revisar)` esta cerrado — el nombre de la carpeta sugiere que alguien todavia lo esta depurando.

## 8. Sitios

| site_id | lat | lon | coordenadas | registros | nota |
|---|---:|---:|---|---:|---|
| LIFEPLAN-AM | — | — | **FALTA** | 706 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PBSOW6 | — | — | **FALTA** | 7,810 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PC5ZY3 | — | — | **FALTA** | 7,655 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PF3FEP | — | — | **FALTA** | 9,298 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PGZHGN | — | — | **FALTA** | 7,944 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PK9FPK | — | — | **FALTA** | 4,742 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PM6MG2 | — | — | **FALTA** | 7,175 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PPO742 | — | — | **FALTA** | 5,462 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PU9JWW | — | — | **FALTA** | 6,522 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PWGL5W | — | — | **FALTA** | 6,769 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| LIFEPLAN-PZ79MN | — | — | **FALTA** | 5,760 | codigo de AudioMoth LIFEPLAN; falta georreferencia |
| MECHEROS-ECY | — | — | **FALTA** | 175 | sitio del proyecto Mecheros (Herrera); bloques NPF |
| MECHEROS-EL_EDEN | — | — | **FALTA** | 190 | sitio del proyecto Mecheros (Herrera) |
| MECHEROS-LOMA_DEL_TIGRE | — | — | **FALTA** | 180 | sitio del proyecto Mecheros (Herrera) |
| MECHEROS-RIO_ABAJO | — | — | **FALTA** | 180 | sitio del proyecto Mecheros (Herrera); bloques TRA |
| MECHEROS-SAN_JACINTO | — | — | **FALTA** | 180 | sitio del proyecto Mecheros (Herrera) |
| MECHEROS-TBS | — | — | **FALTA** | 180 | sitio del proyecto Mecheros (Herrera); este si esta en Tiputini |
| TBS-H1600 | -0.625631 | -76.145719 | ok | 8,497 | camaras: H1600, H1650, H1650-A, H1650-B |
| TBS-H3000 | -0.626161 | -76.156139 | ok | 5,887 | camaras: H3000, H3000-A, H3000-B, H3000B |
| TBS-H750 | -0.632419 | -76.145069 | ok | 4,916 | camaras: H750, H750-A, H750-B |
| TBS-L1200 | -0.711441 | -75.999778 | ok | 33 | camaras: L1200-A, L1200-B |
| TBS-M1400 | -0.619415 | -76.162952 | ok | 5,809 | camaras: M1400, M1400-A, M1400-B |
| TBS-M2200 | -0.622450 | -76.168231 | ok | 9,247 | camaras: M2200, M2200-A, M2200-B |
| TBS-P150 | -0.641069 | -76.143550 | ok | 10,044 | camaras: P150, P150-A, P150-B |
| TBS-P2450 | -0.649861 | -76.142119 | ok | 7,836 | camaras: P2450, P2450-A, P2450-B |
| TBS-P975 | -0.645330 | -76.138530 | ok | 2,354 | camaras: P975, P975-A, P975-B |
| TBS-WPT_-0.6238_-76.1605 | -0.623849 | -76.160467 | ok | 2,840 | nan |
| TBS-WPT_-0.6245_-76.1483 | -0.624531 | -76.148311 | ok | 9,060 | nan |
| TBS-WPT_-0.6278_-76.1697 | -0.627819 | -76.169731 | ok | 9,514 | nan |
| TBS-WPT_-0.6333_-76.1448 | -0.633294 | -76.144818 | ok | 9,885 | nan |
| TBS-WPT_-0.6341_-76.1490 | -0.634092 | -76.148984 | ok | 2,891 | nan |
| TBS-WPT_-0.6343_-76.1646 | -0.634261 | -76.164581 | ok | 3,835 | nan |
| TBS-WPT_-0.6343_-76.1646 | -0.634260 | -76.164580 | ok | 3,075 | nan |
| TBS-WPT_-0.6453_-76.1385 | -0.645331 | -76.138531 | ok | 7,372 | nan |
