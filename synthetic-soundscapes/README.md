# synthetic-soundscapes

Synthetic soundscapes with known labels, built from annotated bird calls of
Tiputini and real forest background from the station. They stand in for the
annotated soundscape test set while that one does not exist, and answer three
questions of the thesis:

1. **Degradation.** How factory BirdNET and the local classifier fall as the
   call gets buried in forest noise, overlaps other species, is low-passed or
   cropped.
2. **The comparison rule of the E2.** Recall at a precision of 0.9, with the
   thresholds fixed on validation data that never touch the test recorder or
   the test noise.
3. **Propagation to the indicator.** How the thresholded output moves observed
   richness and relative vocal activity away from their known true values.

The synthetic clips never replace the annotated test set, and augmented copies
of a call never count as extra annotations (k is the number of distinct calls).

## Data

| Role | Source | Size |
|---|---|---|
| Signal | NatureCube clips reviewed by the Sound Forest Lab, via `../naturecube-benchmark` | 1,453 clips of 5 s (1,322 verified, 131 rejected) |
| Noise | LIFEPLAN sample of the E1 (`~/tbs-muestra`, 4 AudioMoths, 5 Oct 2022), via `../tiputini-hub` | 6,580 segments of 5 s |

Noise segments where BirdNET gives any focal species a confidence ≥ 0.1 are
dropped (332 of 6,912). **Noise is split by recorder like the signal:** PU9JWW and
PWGL5W only for test, PBSOW6 and PGZHGN only for training and validation.

## Pipeline

```bash
make all          # ~25 min on an M-series Mac
```

| Step | Script | Output |
|---|---|---|
| Synthetic clips + BirdNET | `src/make_synthetic.py` | `results/synthetic/`: recipes (`*.csv`), scores for the 21 focal species and 1024-d embeddings (`*.npz`), example WAVs |
| Evaluation | `src/evaluate.py` | `results/eval/`: AP per condition and k, the P* = 0.9 rule with bootstrap CIs, the indicator by noise (`indicator_summary.csv`) and by annotation level k = 1, 2, 4, 8 (`indicator_by_k.csv`, A6) |
| Figures | `src/figures.py` | `results/figures/` |

Sets in `results/synthetic/`:

- `test`: every reviewed clip under 12 conditions (17,436 clips): no added noise;
  noise at +10, +5, 0, −5, −10 and −15 dB SNR; and, with noise at +5 dB, two or
  three species mixed at 0 dB, low-pass at 4 or 2 kHz, and a 2.5 s crop.
- `noise`: 3,265 background-only clips from the test recorders.
- `trainaug`: 3 augmented copies of every clip (noise from the training
  recorders at a random SNR in [−10, +10] dB, plus low-pass or crop with
  probability 0.3 each): 4,359 clips.
- `trainnoise`: 3,315 background-only clips from the training recorders, used
  only to fix thresholds.

Environment: the venv of `../birdnet-amazon-pilot` (Python 3.11.9, birdnetlib
0.18.1, TensorFlow 2.20).

## Design choices

- Same hold-out, focal species, eligible folds and random draws of k as
  `../naturecube-benchmark`. Check: on the clean clips without background,
  the local model gives macro AP 0.895 at k = 8 and BirdNET 0.965, the
  benchmark's numbers.
- SNR is RMS-based: 20 log10(rms(call clip) / rms(noise)). The call clip already
  carries its own recorder's background, so this is a nominal SNR.
- Overlap labels are multi-label: a mix of species A and B is a positive for both.
- Each test condition also includes the background-only clips of its fold, so
  every species is ~1 % of the clips, close to a real deployment.
- Thresholds: lowest score with precision ≥ 0.9 on the training side (clean
  clips, augmented copies, training noise). The local model's validation
  scores are out-of-fold over 5 folds grouped by source clip. Leaving one more
  recorder out, as the E2 planned, is not possible: most species have their
  positives in one or two recorders.

## Results (22 Nov 2026)

Macro AP over 21 focal species, k = 8, mean over 10 seeds:

| Condition | BirdNET | Local | Local + aug |
|---|---|---|---|
| No added noise | 0.961 | 0.879 | 0.874 |
| 0 dB | 0.951 | 0.841 | 0.846 |
| −10 dB | 0.793 | 0.695 | 0.717 |
| −15 dB | 0.693 | 0.610 | 0.636 |
| 3 species overlapping | 0.680 | 0.600 | 0.565 |
| Low-pass 2 kHz | 0.702 | 0.681 | 0.702 |

- BirdNET stays ahead; the gap closes in heavy noise and low-pass with
  augmentation. Under the P* = 0.9 rule no condition shows the local model
  ahead with a 95 % CI that excludes zero. The CI bootstraps the source
  recordings (the 30-min NatureCube WAV of each positive clip, 291 WAVs), not
  single clips; `rule_macro.csv` keeps the clip-level interval of the E3 run as
  `diff_lo_clip` / `diff_hi_clip` for comparison (2 kHz low-pass with
  augmentation: 0.0003 to 0.079 by clip, -0.006 to 0.081 by WAV).
- Augmentation is worth most at small k: at k = 1 it lifts the local model from
  0.755 to 0.828 without added noise.
- Indicator by annotation level (`indicator_by_k.csv`, Fig. `indicator_by_k`): the
  local model's estimated / true activity rises from 0.46 (k = 1) to 0.83 (k = 8)
  without added noise, against 0.88 for BirdNET; at -15 dB from 0.10 to 0.30
  (BirdNET 0.31), and with augmentation from 0.27 to 0.44. The 95 % interval
  bootstraps the recordings of each synthetic deployment (source WAV of a synthetic
  clip, LIFEPLAN recording of a background clip), with the same draws for every
  model, k and seed. Richness is not bootstrapped ("detected at least once" breaks
  the bootstrap); its spread across the draws of positives is reported instead.
- Indicator: estimated activity / true activity equals recall / precision for
  every species and deployment. With thresholds fixed on validation, precision
  stays near 0.9 and recall falls with the noise: BirdNET's estimated vocal
  activity drops from 0.85 of the true value at +10 dB to 0.31 at −15 dB, with
  the same birds.

## BirdNET's last layer fine-tuned (8 Dec 2026)

`src/window_embeddings.py` re-renders the `test` and `noise` sets from the same seed
and stores per-window embeddings (`*_windows.npz`, ~14 min; checks: stored scores
reproduce exactly, window means match the stored embeddings to float16).
`src/finetune_eval.py` (~15 s) adds `birdnet-ft`, BirdNET's own last-layer row
fine-tuned on the same k clean positives as `local` (see
`../naturecube-benchmark/src/warm_head.py`), to `results/eval/ap_macro_ft.csv`. At
k = 0 it reproduces factory BirdNET (macro AP within 2e-5).

At k = 8 it tracks factory BirdNET a little below in mild conditions (0.945 vs 0.961
without added noise) and edges above it under heavy degradation (−15 dB: 0.701 vs
0.693; three species overlapping: 0.698 vs 0.680; low-pass 2 kHz: 0.733 vs 0.702),
always above `local` and `local+aug`. Only Part 1 (average precision); the P* rule and
the indicator were not recomputed for it.

## Noise throughout the day (11 Dec 2026)

`make noise-by-hour` (`src/noise_by_hour.py`, seconds) measures the full-band RMS level of the
576 one-minute clips of the E1 sample, the same RMS that sets the SNR here, and summarizes it
by **local** hour (LIFEPLAN file names are UTC; Ecuador is UTC-5). Over 5 Oct 2022 the median
of the four recorders spans 15.5 dB: quietest at 06:00, loudest at 18:00, when the dusk insect
chorus begins, and 8 to 13 dB above the minimum all night. For a bird that sings the same all
day at +10 dB in the quietest hour, interpolating `indicator_by_k.csv` between SNR steps gives
an estimated/true activity of 0.85 at 06:00 and 0.67 at 18:00 for factory BirdNET (0.38 and
0.21 for the local model with k = 1): a daily cycle made by noise alone. Outputs in
`results/noise/` (`noise_by_clip.csv`, `activity_by_hour.csv`).

## Known limitations

- Signals are Perch detections confirmed by humans: clear calls, one label per
  clip, other species possibly singing unlabeled in the clip.
- Noise comes from one day and four recorders.
- The noise is cleaned with BirdNET at 0.1, which slightly favours BirdNET on
  background-only clips.
