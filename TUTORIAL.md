# Reproduction tutorial

This tutorial goes from a clean copy of the repository to every result of the final
document of the capstone (*Prototipo de un HUB Amazónico para el estudio y seguimiento de la
biodiversidad*, CMP 5992, USFQ, December 2026). Each result is one `make` command in one
folder; Table XII of the document lists them, and the last section of this tutorial maps every
table and figure to its command and output file.

The data are not in the repository (see [step 2](#2-get-the-data)), so a rerun needs them.
Everything runs on a CPU; the times below are for an Apple Silicon laptop.

## 1. Environment

All projects share one Python environment, the one in `birdnet-amazon-pilot/.venv`, because
they all need the same BirdNET build. It needs **Python 3.11** (tested with 3.11.9): TensorFlow
has no wheels for newer versions.

```bash
git clone https://github.com/bpvacar/tiputini-hub-capstone.git
cd tiputini-hub-capstone

# Python 3.11.9, e.g. with pyenv: pyenv install 3.11.9
~/.pyenv/versions/3.11.9/bin/python -m venv birdnet-amazon-pilot/.venv
birdnet-amazon-pilot/.venv/bin/pip install -r birdnet-amazon-pilot/requirements.txt \
    pyarrow==26.0.1 kagglehub==1.0.3 playwright==1.65.2
```

Check that BirdNET loads (its V2.4 weights ship inside `birdnetlib`, nothing to download):

```bash
birdnet-amazon-pilot/.venv/bin/python -c \
  "from birdnetlib.analyzer import Analyzer; print(len(Analyzer().labels), 'classes')"   # 6522 classes
```

Two optional extras:

- **Perch 2.0**, only for the Perch rows of Table VII. Download the model once from Kaggle; it
  lands in `~/.cache/kagglehub/`, where `naturecube-benchmark/src/run_perch.py` looks for it:

  ```bash
  birdnet-amazon-pilot/.venv/bin/python -c "import kagglehub; print(kagglehub.model_download('google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1'))"
  ```

- **Headless Chromium**, only for the screenshot of the HUB demonstration (Fig. 9):
  `birdnet-amazon-pilot/.venv/bin/playwright install chromium`.

Every `Makefile` calls that environment as `PY ?= ../birdnet-amazon-pilot/.venv/bin/python`;
to use another one, pass it: `make all PY=/path/to/python`. `make help` in each folder lists its
commands.

## 2. Get the data

The station's data and the NatureCube data are not redistributed: they belong to Tiputini
Biodiversity Station (TBS), to the Sound Forest Lab of the University of Wisconsin–Madison and
to the people who collected them. Researchers with access to USFQ's network storage find the
canonical copies on `h200:/NAS`; anyone else has to request them from TBS and from the Sound
Forest Lab. Each input goes where the code expects it:

| Input | Where it goes | Used by |
|---|---|---|
| TBS Dropbox inventory, `tbs-dropbox-full-inventory-enriched-2026-09-02.csv` (242 MB) | repository root | `tiputini-hub` |
| Deliverable 1 sample: 576 one-minute LIFEPLAN clips (`.DAT`), four recorders, 5 Oct 2022 | `~/tbs-muestra/<recorder folder>/` | `tiputini-hub` (BirdNET on the sample), `synthetic-soundscapes` |
| NatureCube export: `audio_detections.csv` and `clips/Bioacoustics/` (2,969 mp3 clips) | `naturecube-benchmark/data/` | `naturecube-benchmark`, `synthetic-soundscapes`, `guia-waorani` |
| Waorani bird sound guide, 3,158 audio files | `guia-waorani/audio/` | `guia-waorani` |

`naturecube-benchmark/data/NATURECUBE_README.md` describes the export, and
`tiputini-hub/README.md` the inventory. The guide's provenance and licence are not
documented, so neither its audio nor anything derived from it (embeddings, spectrograms) is in
the repository; only its metadata, code and metrics are.

What *is* versioned is every aggregated result: metrics, curves, tables and figures. That is
how a rerun is checked (step 4).

## 3. Run each experiment

Run the folders in this order: later ones read the outputs of earlier ones.

### 3.1 `tiputini-hub`: the HUB database, the sample and the demonstration

```bash
cd tiputini-hub
make normalize observations frame   # inventory -> out/hub.sqlite (schema v0.2, Table X) + sample frame; ~1 min
make table                    # BirdNET detections of the sample by time of day (Table VI)
make demo                     # out/demo/index.html: map, species lists, partial indicator (Figs. 9-10)
make screenshot               # out/demo/hub_demo_sites.png and hub_demo_indicator.png, the figures (needs Chromium)
cd ..
```

`make readiness` regenerates the readiness report (`out/READINESS.md`). To browse the
demonstration: `python3 -m http.server 8765 -d tiputini-hub/out/demo` and open
`http://localhost:8765`. The BirdNET detections of the sample are versioned
(`out/birdnet/detections.csv`), so `make table` and `make demo` do not need the audio; to
recompute them from it, run `pipeline/run_birdnet_tbs.py` as its header explains (about 7
minutes). The standardized view in the Amazon.ia formats (Table III) is built on the station's
network copy and is described in `out/amazonia/README.md`.

### 3.2 `naturecube-benchmark`: the learning curve and the four models

```bash
cd naturecube-benchmark
make all                      # BirdNET on the 2,920 clips + both learning curves (Fig. 3), ~3 min
make figure                   # Fig. 3 in Spanish and English (results/figures/)
make perch curve-perch        # Perch 2.0 and the local model on its embeddings (Table VII), ~4 min
make finetune                 # BirdNET's last layer fine-tuned, C = 1 and C = 0.01, 0.1, 10, ~4 min
make confusions               # where BirdNET's top species differs from the verified one (Section VIII)
cd ..
```

The curves are in `results/curve-recorder*/` (one recorder held out) and
`results/curve-date*/` (10-day blocks held out): `curve.csv` has the macro average precision per
model and $k$, `per_species.csv` the value per species. `make all` also checks that the direct
TFLite call reproduces `birdnetlib` (`--check`).

### 3.3 `guia-waorani`: the Waorani guide as a reference

```bash
cd guia-waorani
make embed                    # BirdNET embeddings of every guide file (needs guia-waorani/audio/)
make curves                   # learning curves with the curated guide, both hold-outs, ~2 min
make curves-raw               # the same with the guide as it came, without curation
cd ..
```

### 3.4 `synthetic-soundscapes`: degradation, comparison rule and indicator

```bash
cd synthetic-soundscapes
make all                      # 28,375 synthetic clips, BirdNET scores, evaluation, figures; ~25 min
make finetune                 # the fine-tuned last layer on the same clips; ~15 min
make noise-by-hour            # background noise by local hour and its effect on the indicator; seconds
cd ..
```

`make all` writes the clips to `results/synthetic/` (not versioned: they contain Sound Forest
Lab audio) and the metrics to `results/eval/`: average precision by condition and $k$
(`ap_macro.csv`, Fig. 5 and Table VIII), the rule at a target precision of 0.9 with bootstrap
intervals (`rule_macro.csv`, Table IX) and the indicator by noise and by annotation level
(`indicator_summary.csv` and `indicator_by_k.csv`, Figs. 6 and 7). `make noise-by-hour` needs
`results/eval/indicator_by_k.csv`, so it goes after `make all`.

### 3.5 `birdnet-amazon-pilot`: the Deliverable 1 pilot (optional)

The pilot is not part of the final results, but it is where the method was first tried, on
focal recordings of six Amazonian species from iNaturalist and xeno-canto. Its README explains
how to download the audio (`scripts/fetch_xenocanto.py`) and `make all` reruns it; the results
are in `results/PILOT_RESULTS.md`.

## 4. Check the results

Because the aggregated results are versioned, a correct rerun leaves the working tree clean:

```bash
git status --short    # nothing but new untracked outputs
git diff --stat       # only "seconds" fields in summary.json files may change
```

The only values that change from run to run are the run times stored in `summary.json`.
For example, on 11 December 2026 `make normalize observations frame` rebuilt the HUB with the
row counts of Table X, and `make table`, `make demo`, `make finetune`, `make curve-perch` and
`make curves` reproduced every versioned output exactly. Any other difference means the data, the environment or the code
differ from the ones the document used.

## 5. From the document to the code

Numbering is the same in the Spanish and English versions of the document.

| In the document | Command | Output |
|---|---|---|
| Table III, standardized view | `tiputini-hub`: `pipeline/amazonia_standard.py` and `amazonia_link.py`, on the network copy (see `out/amazonia/README.md`) | `tiputini-hub/out/amazonia/summary.json` |
| Table VI, detections by time of day | `tiputini-hub`: `make table` | `tiputini-hub/out/birdnet/table_by_band.csv` |
| Fig. 3, learning curve | `naturecube-benchmark`: `make all`, `make finetune`, `make figure` | `naturecube-benchmark/results/curve-*/curve.csv`, `results/figures/` |
| Table VII, macro AP by $k$ | `naturecube-benchmark`: `make all`, `make perch curve-perch`, `make finetune` | `naturecube-benchmark/results/curve-{recorder,date}{,-perch,-ft}/curve.csv` |
| Waorani guide (Section VI-C) | `guia-waorani`: `make curves`, `make curves-raw` | `guia-waorani/results/curve-*/curve.csv` |
| Fig. 4, Fig. 5 and Table VIII, synthetic set | `synthetic-soundscapes`: `make all`, `make finetune` | `synthetic-soundscapes/results/eval/ap_macro.csv`, `ap_macro_ft.csv`, `results/figures/` |
| Table IX, recall at a precision of 0.9 | `synthetic-soundscapes`: `make all` | `synthetic-soundscapes/results/eval/rule_macro.csv` |
| Figs. 6 and 7, propagation to the indicator | `synthetic-soundscapes`: `make all` | `synthetic-soundscapes/results/eval/indicator_summary.csv`, `indicator_by_k.csv` |
| Fig. 8, noise throughout the day | `synthetic-soundscapes`: `make noise-by-hour` | `synthetic-soundscapes/results/noise/activity_by_hour.csv` |
| BirdNET's confusions (Section VIII-B) | `naturecube-benchmark`: `make confusions` | `naturecube-benchmark/results/confusions.csv` |
| Table X, ingestion schema | `tiputini-hub`: `make normalize observations` | `tiputini-hub/schema/hub.sql`, `schema/ingest_contract.md`, `out/hub.sqlite` |
| Figs. 9 and 10, HUB demonstration | `tiputini-hub`: `make demo`, `make screenshot` | `tiputini-hub/out/demo/` |
| The 70 works of the literature review | — | [`docs/literature.md`](docs/literature.md) |

The code of the HUB's audio labeler and its event detector (Section IV-C) is in
[`audio-labeler/`](audio-labeler/README.md). It runs next to Label Studio on a USFQ server, with
the audio; the light outputs of its index, which give the figures of Section IV-C, are in
`audio-labeler/index-p14/`.

## Automated tests

From the root, with the environment of step 1:

```bash
make test      # pytest, under a second
```

[`tests/test_invariants.py`](tests/test_invariants.py) checks three invariants: the identity
estimated / true vocal activity = recall / precision on every row of
`synthetic-soundscapes/results/eval/indicator_raw.csv`; the LIFEPLAN decoding (432 B header, XOR
0x55, and the key detection) on synthetic bytes; and that no recording falls on both sides of a
fold, by recorder or by date.
[`tests/test_labeler_index.py`](tests/test_labeler_index.py) recomputes the labeler's figures
(hours, events, event coverage, species in BirdNET) from its versioned index.

## Delivered version

The version delivered with the final document is the tag `final`.
