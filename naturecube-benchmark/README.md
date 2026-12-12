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
| Perch 2.0 | `src/run_perch.py` | `results/perch/`: logits (clips × 14795), embeddings (clips × 1536), top-5 per clip |
| Curves on Perch embeddings | `src/learning_curve.py --model perch [--split date]` | `results/curve-<split>-perch/` |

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

## Perch 2.0 (23 Nov 2026)

Official model `google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1`
(Kaggle, Apache 2.0), downloaded with `kagglehub` to `~/.cache/kagglehub/`. One 5 s
clip = one Perch window at 32 kHz; 3.5 min for 2,920 clips. Its top-1 equals the
NatureCube (Perch) label on 85.5% of clips. Same focal species, folds, seeds and
draws of k as above; the BirdNET curves reproduce exactly.

| Model | Recorder hold-out (21 sp) | Date hold-out (49 sp) |
|---|---|---|
| Factory BirdNET | 0.965 | 0.943 |
| Factory Perch 2.0 | 0.986 | 0.963 |
| Local on BirdNET embeddings, k = 8 | 0.895 | 0.932 |
| Local on Perch embeddings, k = 1 | 0.930 | 0.905 |
| Local on Perch embeddings, k = 8 | 0.975 | 0.981 |

**Biased in Perch's favour:** every positive is a clip Perch itself selected with a
high score. The local model on Perch embeddings beats factory BirdNET at k = 8 by
recorder (10/21 species) and at k = 2 by date, but a fair comparison needs the
independent test set.

## BirdNET's last layer fine-tuned (8 Dec 2026)

Transfer learning proper: `src/warm_head.py` extracts BirdNET's output layer
(`CLASS_DENSE_LAYER`, 6522 x 1024 on the 1024-d `GLOBAL_AVG_POOL`; checked against the
model's own logits, max error 2.6e-5) and fine-tunes the species' row on the same k
positives and negatives as the local model: `1/2 ||w - w0||^2 + C * balanced log-loss`,
C = 1 fixed beforehand. Trained on the clip embedding, scored like factory BirdNET (max
logit over the three windows), so k = 0 is factory BirdNET exactly.
`src/finetune_curve.py --split {recorder,date} [--C c]` -> `results/curve-<split>-ft*/`
(~20 s by recorder, ~45 s by date; it also re-checks that the local model reproduces to
1e-16). `make finetune` runs both splits with C = 1 and the C = 0.01, 0.1, 10 sensitivity
(~4 min).

| Macro AP | k = 1 | k = 2 | k = 4 | k = 8 | Factory |
|---|---|---|---|---|---|
| Recorder, fine-tuned | 0.944 | 0.949 | 0.952 | 0.950 | 0.965 |
| Date, fine-tuned | 0.941 | 0.948 | 0.956 | **0.965** | 0.943 |

Above the local model at every k (+0.15 at k = 1 by recorder). By date it beats factory
BirdNET on average from k = 2 (0.948 vs 0.943); with a recorder held out it stays 0.01-0.02 below. Same picture
for C = 0.01, 0.1 and 10. Part of the gap to the local model is pooling (window max vs
mean): `birdnet-ft-mean` and `scratch-raw` in `raw.csv` separate the two effects.

## BirdNET's confusions (11 Dec 2026)

`make confusions` (`src/confusions.py`) compares BirdNET's top species for each verified clip
(max over windows) with the species the Sound Forest Lab verified: they differ in 178 of the
1,322 clips (13.5%), mostly between species of the same genus or with similar songs
(*Lophostrix cristata* as *Nothocrax urumutum*, 13 clips; *Crypturellus variegatus* as
*Tinamus major*, 6) and a few taxonomy synonyms (*Rufirallus* / *Anurolimnas castaneiceps*).
Pairs in `results/confusions.csv`.

## Known issues

- None of the 21 focal species has a Perch rejection, so the 131 rejections are
  negatives for everyone but hard negatives for no focal species.
- Clip offset within its 30-min WAV is unknown (`_0000` is a counter).
- `start_timestamp` in the export is local time labelled as UTC; date and hour
  come from the file name.
