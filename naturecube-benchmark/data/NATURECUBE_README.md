# Soundscape Baselines (Sound Forest Lab): NatureCube data for Tiputini

USFQ working copy of everything the Sound Forest Lab (University of Wisconsin–Madison,
Zuzana Buřivalová) makes downloadable on NatureCube / Okala, project "Ecuador"
(organisation 18, project 60). The data belong to the Sound Forest Lab and are shared
with USFQ through platform access granted on 29 Sep 2026.

## Contents

| Path | Contents |
|---|---|
| `audio_detections.csv` | Perch 2.0 detections, one row per 5 s clip (2,969) |
| `camera_detections.csv` | Camera trap detections, one row per photo or video (879) |
| `media/Bioacoustics/` | 2,969 mp3 clips, 5 s, 48 kHz, mono (168 MB) |
| `media/Cameras/` | 704 JPG photos (1536×1080) and 175 m4v videos (1.3 GB) |
| `download_media.py` | The script that downloaded the media from the original exports |

Both CSV files are the NatureCube map exports (29 Sep 2026) without the signed URLs;
the `media` column points to the file under `media/`, with the same relative path as in
the NatureCube bucket. `media_file_reference_location` is the original file name on the
Sound Forest Lab side.

## Audio

- Recorders E1–E6 (`101E1ARU1` … `101E6ARU6`), 31 Oct – 29 Nov 2023, 30 days each,
  plus 49 detections in the audio of camera trap videos (`…WC…`), Aug–Sep 2023.
- `label_status`: 1,322 `verified` (152 species); 131 `modified` (the Perch species was
  rejected: 105 left without a label, 26 changed to "Aves"); 1,516 `ai_derived` (not
  reviewed). The original Perch label and every change are in `segment_history`.
- `prediction_accuracy` is the Perch score (0–100).

## Camera traps

- Cameras E1–E6 (`101E1WC1` … `101E6WC6`), 28 Aug – 3 Nov 2023. Most files come from
  E6 (403), E4 (238) and E5 (179).
- `label_status`: 243 `verified`, 28 `modified`, 608 `ai_derived`. Verified species are
  almost only felids: *Leopardus pardalis* (217), *Panthera onca* (8), *Puma concolor* (8),
  plus *Homo sapiens* (8) and *Tapirus terrestris* (1). Everything else is an AI label.
- Bounding boxes are shown on NatureCube but are not part of the export.
- Some AI labels are unlikely at Tiputini (*Dasyprocta punctata*,
  *Odocoileus virginianus*): check them before use.

## Known limitations

- **Audio is a sample of the Perch output, not the full output:** about 15 detections
  per recorder per day (at most 30), median score 99.8. The selection criterion is not
  documented.
- `start_timestamp` of an audio clip is the start of its 30-min WAV file, not of the
  clip; the `_0000`, `_0001`… suffix does not give its position within the WAV.
- Audio clips are lossy mp3, not the original WAV files. The raw recordings (continuous,
  30-min WAV files at 44.1 kHz, BAR-LT recorders; Yoh et al. 2026, *Global Change
  Biology* 32(5):e70917), the full year and the acoustic indices are on the Sound
  Forest Lab server, not on NatureCube.
- Verification was done under a shared account (`soundforestlab`), so there is no
  per-person verifier ID.

Downloaded by Benjamín Vaca (USFQ) on 29 Sep 2026.
