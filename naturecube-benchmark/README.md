# naturecube-benchmark

First run of the thesis method on annotated audio from Tiputini: factory BirdNET
V2.4 against a local classifier on frozen BirdNET embeddings, on the Perch 2.0
detections that the Sound Forest Lab verified on NatureCube (Soundscape Baselines
Project, recorders E1–E6, 31 Oct – 29 Nov 2023).

**This is a preliminary result.** Every positive is a Perch detection with a high
score (median 99.8) that a human confirmed, so these are easy, clear calls, and each
clip carries a single label. It measures how well each model separates confirmed
detections of one species from those of others. It is not recall on soundscapes;
that needs a test set annotated in full without model predictions.

## Data

`data/` is a working copy of the NatureCube download, taken from
`deeplearning-srv:~/naturecube-download/`. The canonical copy, verified by md5,
is on `h200:/NAS/INVESTIGACIÓN TBS/DATA/Soundscape Baselines - Sound Forest Lab/NatureCube_2023/`:

- `audio_detections.csv`: the map export without the signed URLs, one row per clip
- `clips/Bioacoustics/`: 2,969 mp3 clips, 5 s, 48 kHz, mono
- `NATURECUBE_README.md`: provenance and known limitations

The data belong to the Sound Forest Lab (UW–Madison) and are shared with USFQ.

## Pipeline

```bash
make all          # ~3 min on an M-series Mac
```

| Step | Script | Output |
|---|---|---|
| BirdNET | `src/run_birdnet.py` | `results/birdnet/`: scores (clips × 6522), embeddings (clips × 3 windows × 1024), top-5 per clip |
| Focal species | `src/focal_species.py` | `results/focal_species.csv` |
| Curve | `src/learning_curve.py --split recorder` | `results/curve-recorder/` |
| Sensitivity | `src/learning_curve.py --split date` | `results/curve-date/` |

Environment: the venv of `../birdnet-amazon-pilot` (Python 3.11.9, birdnetlib 0.18.1,
TensorFlow 2.20). `src/run_birdnet.py` calls the TFLite model directly to get
scores and embeddings in one pass; `--check` confirms that its probabilities equal
birdnetlib's `predict()` on the same window (max |diff| = 0 on 30 Sep 2026).

## Design choices

- **Windows.** Each 5 s clip is read as three full 3 s windows (0, 1, 2 s).
  Clip score = max over windows; clip embedding = mean over windows.
- **No location filter** on BirdNET: scores for all 6522 classes.
- **Hold-out by recorder.** Detections of a species cluster in one or two
  recorders, so no species has 16 training positives in every fold. A species is
  evaluated only on the folds where it has ≥ 8 training positives and ≥ 1 test
  positive, and on the same folds for every k.
- **Focal species** = in BirdNET's labels and ≥ 5 test positives on those folds:
  21 species with recorder hold-out.
- **Model**: logistic regression (class_weight="balanced"), one per species and
  fold, no tuning. Negatives: every other annotated clip from the training
  recorders.
- **Metric**: average precision per species on the pooled out-of-fold scores,
  macro-averaged; 10 seeds for the choice of the k positives.

## Results (30 Sep 2026)

| Hold-out | Species | BirdNET | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|---|
| One recorder | 21 | 0.965 | 0.794 ± 0.023 | 0.830 ± 0.027 | 0.867 ± 0.018 | 0.895 ± 0.011 |
| 10-day blocks | 49 | 0.943 | 0.772 ± 0.022 | 0.845 ± 0.009 | 0.904 ± 0.010 | 0.932 ± 0.004 |

Macro average precision, mean ± SD over 10 seeds. No crossing up to k = 8. The
local model beats BirdNET on 4 of 21 species at k = 8 with recorder hold-out, and on
15 of 49 with date hold-out.

## Known issues

- None of the 21 focal species has a Perch rejection, so the 131 rejections are
  negatives for everyone but hard negatives for no focal species.
- Clip offset within its 30-min WAV is unknown (`_0000` is a counter).
- `start_timestamp` in the export is local time labelled as UTC; date and hour
  come from the file name.
