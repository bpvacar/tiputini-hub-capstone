# Amazon.ia standard view of the TBS workspace

The camera-trap photos and the audio of `/NAS` (the `Tiputini-workspace` copy of the TBS
Dropbox), organised in the formats Amazon.ia adopted on 23 Apr 2026: **Camtrap DP** for
camera traps, and **Darwin Core + Humboldt Extension** for audio (there is no acoustic
standard yet; Amazon.ia is still exploring an adaptation of Camtrap DP).

**Every media file here is a hard link, not a copy.** It is the same file as the original
in `INVESTIGACIÓN TBS/DATA/…`: it takes no extra space, and **editing it here edits the
original**. Deleting a link here does not delete the original. Do not open these files with
tools that rewrite them in place (EXIF editors). The metadata files (`*.csv`, `*.txt`,
`*.json`, `*.xml`) are new files.

Built on 23 Nov 2026 by `tiputini-hub/pipeline/amazonia_standard.py` (plan, on the Mac)
and `amazonia_link.py` (links, on the A100). Scope: photos and audio only; videos, drone,
insect and hyperspectral data are not included yet.

## Layout

| Path | Contents |
|---|---|
| `camera-traps/` | Camtrap DP 1.0.2 package: `datapackage.json`, `deployments.csv`, `media.csv`, `observations.csv`, and `media/<deploymentID>/` |
| `acoustics/` | Darwin Core Archive: `meta.xml`, `event.txt` (Event core), `humboldt.txt` (Humboldt Extension), `multimedia.txt` (Audubon Core), `occurrence.txt`, and `media/<deploymentID>/` |
| `pending/` | Files that cannot meet the standard yet, linked under `pending/<modality>/<reason>/<original path>` |
| `pending.csv` | Each pending file, its reason and its link |
| `duplicates.csv` | Exact copies left out (same content hash); the kept copy is listed |
| `manifest.tsv` | Every link: original path → link path |
| `summary.json` | The counts below |

## What meets the standard, and why the rest does not

| | Standard | Pending | Main reason for pending |
|---|---:|---:|---|
| Camera-trap photos (284 825) | **105 703** in 164 deployments, 25 stations | 178 842 (+280 duplicates) | LIFEPLAN cameras have no coordinates (90 735); plot cameras (Harpía/Puma grids), Yasuní, the On/Off-trail study and unlabelled cards have no station code that maps to a site (70 159); stations not in any site sheet, e.g. M3600, M4500, P1150, Pu275 (15 179) |
| Audio files (76 084) | **3 470** in 33 deployments (NatureCube E1–E6, Mecheros HAR/EPF/LOMA) | 72 614 | LIFEPLAN recorders have no coordinates (71 978); Mecheros ECY, Río Abajo and San Jacinto (535) |

Observations: 10 114 for photos (9 624 written by the original team in file or folder names,
or verified on NatureCube; 490 NatureCube AI labels, marked `machine`). Occurrences: 2 815
for audio, all from the NatureCube export (Perch 2.0), of which 1 322 were verified by the
Sound Forest Lab.

## Rules

- **Coordinates are never invented.** Sources, in order: the TBS site sheet
  (`Inventario, Sitios de estudio y Metadatos.xlsx`), the GPS files used by tiputini-hub,
  `ARU_ID_Database.xlsx` for Mecheros, and folder names that are GPS points (2026.06).
  H750 = H700 and H1600 = H1650 (same point, two names). San Jacinto's nine points share
  one ARU id, so they stay pending.
- **Deployment = station × year**, the same convention as the Label Studio exporter.
  Installation dates are not recorded, so start and end are the first and last file.
- **Timestamps** are local time, UTC−05:00, to the second or minute: file name or EXIF,
  as resolved by tiputini-hub. Photos whose camera clock failed (1 638) or whose date is
  only a day or an interval (1 131) are pending. NatureCube camera times are stored with a
  `Z` but are the camera's local clock.
- LIFEPLAN audio is `.DAT` (XOR-obfuscated PCM, see `tiputini-hub/src/lifeplan_dat.py`).
  When coordinates arrive it must be converted to WAV/FLAC, which needs a real copy.

## Not for publication yet

Licence, rights holder and contributors are not confirmed with TBS, and the Label Studio
annotations (project 7) are not merged in. `filePublic` is `false` everywhere.
