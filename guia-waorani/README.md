# guia-waorani

Does a free set of focal reference recordings save local annotations? The
NatureCube learning curve (`../naturecube-benchmark`) rerun with and without the
recordings of the Waorani bird sound guide as extra training data.

## Data

`audio/` holds the 3,158 recordings (mp3/m4a) of the public Google Drive folder
"Vocalizaciones de Aves_Guia Waorani", shared by Ciara Wirth (TBS) on 26 Oct 2026,
plus its note `finding missing bird files.odt`. They were downloaded file by file
from the listing in `manifest.csv`.

Provenance is only partly known. The note documents ~20 clips filled in from
xeno-canto in May 2017, under CC BY-NC-ND / BY-NC-SA licences. The origin and
licence of the rest are undocumented. **Do not redistribute this audio** and do not
load it into the HUB until that is cleared.

The files are focal recordings, numbered 1–618 (~598 species), with no site, date or
recorder. They are used **for training only**. BirdNET was trained on xeno-canto and
Macaulay Library, so it has probably heard some of them, which would invalidate any
test on them.

## Pipeline

`make curves` reruns the two curves the report cites (curated guide, relabels, both
hold-outs; ~3 min). It needs `results/embeddings.npz` (`make embed`, from `audio/`) and
the NatureCube export in `../naturecube-benchmark/data/`; neither is versioned.
`make curves-raw` reruns the uncurated curves. The step by step:

```bash
PY=../birdnet-amazon-pilot/.venv/bin/python
python3 src/parse_listing.py folder.html manifest.csv   # saved embeddedfolderview page
python3 src/download.py manifest.csv audio/
python3 src/map_birdnet.py data/guide_inventory.csv \
    ../birdnet-amazon-pilot/.venv/lib/python3.11/site-packages/birdnetlib/models/analyzer/BirdNET_GLOBAL_6K_V2.4_Labels.txt \
    mapping.csv
$PY src/embed_guide.py                                   # results/embeddings.npz
$PY src/curve_with_guide.py --split recorder             # results/curve-recorder-birdnet/
$PY src/curve_with_guide.py --split date
$PY src/curve_with_guide.py --split recorder --selection energy
$PY src/curve_with_guide.py --split date --selection energy
```

| Step | Script | Output |
|---|---|---|
| Listing | `src/parse_listing.py` | `manifest.csv` (Drive id, file name) |
| Download | `src/download.py` | `audio/` |
| Names → BirdNET | `src/map_birdnet.py` | `mapping.csv`: 606 numbers → 562 labels; 36 species are not in BirdNET V2.4 |
| Embeddings | `src/embed_guide.py` | `results/embeddings.npz`: every 3 s window (hop 1 s), 1024-d, plus the score for the file's species, top-1 label and RMS |
| Curves | `src/curve_with_guide.py` | `results/curve-<split>-<selection>/` |

## Design

Everything about NatureCube is the benchmark's: clips, folds, eligible folds,
focal species, seeds and the RNG draw of the k local positives. The `local` variant
must reproduce `learning_curve.py`, and the script stops if it does not.

- **local**: k local positives against every other annotated training clip.
- **+guide**: the same, plus one 5 s segment per guide file of the species as
  positives. At k = 0 the guide alone trains the model.
- **+guide±**: +guide, plus one segment per guide file of every other species as
  negatives, so the model cannot learn "focal recording" as a shortcut.

A segment is 3 consecutive windows, the same representation as a NatureCube clip.
`--selection birdnet` takes the segment where BirdNET scores the species highest.
`--selection energy` takes the loudest segment that BirdNET does not call human
voice, which is the check that does not lean on BirdNET.

Only species with guide files are compared. The test set is always NatureCube.
It inherits the benchmark's limit: positives are Perch detections confirmed by a
human (easy calls, one label per clip), so this is not recall on soundscapes.

## Results (26 Oct 2026)

Macro average precision, 10 seeds, `--selection birdnet`. The `local` row reproduces
`learning_curve.py` (max |AP diff| 1.1e-16) on the species that have guide files.

| Hold-out | Variant | k=0 | k=1 | k=2 | k=4 | k=8 |
|---|---|---|---|---|---|---|
| recorder (20 sp; BirdNET 0.963) | local | — | 0.793 | 0.825 | 0.862 | 0.890 |
| | +guide | 0.785 | 0.835 | 0.856 | 0.872 | 0.889 |
| | +guide± | 0.889 | 0.898 | 0.904 | 0.913 | 0.917 |
| 10-day blocks (46 sp; BirdNET 0.941) | local | — | 0.773 | 0.843 | 0.902 | 0.930 |
| | +guide | 0.780 | 0.851 | 0.877 | 0.909 | 0.930 |
| | +guide± | 0.892 | 0.905 | 0.916 | 0.928 | 0.940 |

- With guide negatives and no local positives, the guide matches 8 local positives per
  species under the recorder hold-out.
- Guide positives alone stop helping by k=8. The guide negatives do the work.
- `--selection energy` agrees within 0.01.
- Factory BirdNET is still ahead in macro AP.
- "k=0" still uses the local negatives: every other annotated training clip.

## Diagnosis of species the guide hurts

`src/diagnose_species.py` drops each guide file of a species in turn (same folds,
seeds and draws) and lists the NatureCube negatives the guide-only model ranks
highest. `src/plot_spectrograms.py` puts the selected guide segments next to verified
NatureCube clips (`results/spectrograms/`). Output for the three species that got
worse is in `results/diagnose-date-birdnet.txt`.

- *Willisornis poecilinotus*: the guide has call, playback and alarm files. NatureCube
  positives are all song.
- *Cyanoloxia rothschildii*: number 464 predates the split. It mixes Amazonian and
  Blue-black Grosbeak songs, and `464-5 Blue-naped Chlorophonia.mp3` is misnumbered.
- *Platyrinchus coronatus*: the song is right. In NatureCube it is faint and sits under
  the 5–8 kHz insect bands, and the test set has only 5 positives.

The exclusions were chosen after looking at test clips, so the cleaned numbers are
optimistic. The next step is a blind filter over the whole guide, followed by a rerun:
- drop file names containing `call`, `alarm` or `pb`;
- drop files whose BirdNET top label is another species;
- drop files whose name does not match their number.

## Blind curation

`src/curate_guide.py <inventory.csv> curation.csv` flags guide files without looking at
NatureCube. It uses three rules:
- `name`: the file names another species (typo-tolerant); 11 files.
- `calls`: call or alarm files of species that also have song or duet files; 299 files.
- `birdnet`: BirdNET's majority top label is another species; 600 files.

`curve_with_guide.py --curated {all,positives} [--rules ...]` drops the flagged files.
Results are in `results/curve-<split>-<selection>-curated-*`.

- `--rules name birdnet` raises +guide± a little in all 8 split × selection cells.
  At k=0 under the recorder hold-out it reaches 0.911.
- `calls` is wrong. NatureCube also verifies manakin calls: *Tyranneutes*,
  *Ceratopipra* and *Chiroxiphia* drop by 0.10–0.25 at k=0.
- Dropping `calls` was decided after the first curated run, so treat it as post hoc.

## Misnumbered files

`relabel.csv` reassigns 11 files filed under another species' number to the species
they name (69 → *Machaeropterus striolatus*, 355 → *Tringa flavipes*, the chlorophonia
under 464 → *Chlorophonia cyanea*). `embed_guide.py` and `curate_guide.py` read it, and
the `name` rule skips those files.
- The re-extracted `results/embeddings.npz` is identical except for the target score of
  those 11 files. The previous one is `results/embeddings-before-relabel.npz`.
- `curation-before-relabel.csv` is the curation the `curated-*` runs before 27 Oct used.

With `--curated all --rules name birdnet --tag relabeled`, +guide± reaches 0.942 at k=8
under the date hold-out (47 species), the same as factory BirdNET. Under the recorder
hold-out it reaches 0.924, against BirdNET's 0.963.

## Rerun on 30 Nov 2026

`make curves` reproduces the report's curated curves exactly (no diff). The uncurated
curves (`curve-{recorder,date}-birdnet`) were rerun on the relabeled embeddings, so they
differ from the table above by at most 0.012: +guide± at k=0 is 0.891 by recorder (was
0.889) and 0.897 by date (was 0.892), with 47 species by date. The conclusion does not
change: without any curation, the guide alone matches 8 local positives by recorder
(0.891 vs 0.890) and sits between 2 and 4 by date (0.843 and 0.903).
