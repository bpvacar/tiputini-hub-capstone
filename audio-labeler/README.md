# Audio labeler and event detector

Snapshot of the HUB's audio labeler (Section IV-C of the final document), copied from the
`audio/` folder of the HUB's Label Studio deployment (commit `6ea1c76` of that repository) so
that its code is versioned with the capstone. It runs next to Label Studio on a USFQ server,
with the audio; it does not run on its own from this repository.

| File | What it does |
|---|---|
| `events.py` | Model-free event detector: per-band background, opens an event 8 dB above it and closes it below 4 dB |
| `index.py` | Builds a project's index: BirdNET windows and detected events, their embeddings and scores, and `meta.json` with the totals (hours screened, event coverage) |
| `birdnet.py`, `sound.py` | BirdNET V2.4 scoring and embeddings; audio loading and spectrograms |
| `server.py`, `web/` | The grid to confirm or reject a species on 3-s segments, ranked by BirdNET, embedding similarity, model predictions or events |
| `effort.py` | Effort log per person and session: minutes, segments reviewed and confirmed |
| `hubdata.py` | Reads the HUB spaces and projects from Label Studio |
| `docker/` | Image and pinned requirements of the labeler |

The figures quoted in the document (6,059 events covering 44% of NatureCube's 4.1 h; 247 of
the 251 vocabulary species in BirdNET) come from the index of project 14, built on the server on
5 December 2026 with

    docker compose --profile audio run --rm audio-index --project 14

[`index-p14/`](index-p14/) versions its light outputs: `meta.json` (totals and detector
parameters), `species.json`, `files.csv` (one row per clip) and `segments.csv` (every window and
event). The embeddings and scores (38 MB) and the audio stay on the server.
`tests/test_labeler_index.py` (`make test` at the root) recomputes the figures from these files.

No credentials are stored here: the labeler uses the Label Studio session of whoever opens it.
