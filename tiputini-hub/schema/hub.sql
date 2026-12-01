-- Tiputini HUB: SQLite schema of out/hub.sqlite (contract: schema/ingest_contract.md).
--
-- One file defines every table, its keys and its allowed values. src/normalize.py
-- creates the five core tables from it and pipeline/load_observations.py adds the
-- NatureCube contribution, the model detections and the human annotations. Both
-- finish with PRAGMA foreign_key_check and stop if any key does not resolve.
--
-- Dates are ISO 8601 text in the site's local time (UTC-5). Booleans are 0/1.

CREATE TABLE sites (
    site_id       TEXT PRIMARY KEY,               -- dwc:locationID / camtrap deployments.locationID
    site_label    TEXT,                           -- dwc:locality / camtrap locationName
    lat           REAL CHECK (lat BETWEEN -90 AND 90),     -- dwc:decimalLatitude
    lon           REAL CHECK (lon BETWEEN -180 AND 180),   -- dwc:decimalLongitude
    coord_source  TEXT,                           -- dwc:georeferenceSources
    coord_status  TEXT NOT NULL CHECK (coord_status IN ('resolved', 'MISSING')),
    modalities    TEXT,
    n_records     INTEGER,
    note          TEXT                            -- dwc:locationRemarks
);

CREATE TABLE deployments (
    deployment_id        TEXT PRIMARY KEY,        -- camtrap deploymentID / dwc:eventID (parent)
    project              TEXT NOT NULL,           -- dwc:datasetName / camtrap project.title
    modality             TEXT NOT NULL CHECK (modality IN ('audio', 'image', 'video')),
    device_id            TEXT,                    -- camtrap cameraID
    site_id              TEXT REFERENCES sites(site_id),
    position             TEXT,                    -- camtrap cameraHeight / habitat note
    start_ts             TEXT,                    -- camtrap deploymentStart / dwc:eventDate start
    end_ts               TEXT,                    -- camtrap deploymentEnd / dwc:eventDate end
    n_files              INTEGER,
    bytes                INTEGER,
    duration_h           REAL,                    -- eco:samplingEffortValue (hours)
    in_duplicates_folder INTEGER CHECK (in_duplicates_folder IN (0, 1)),
    source_folder        TEXT
);

CREATE TABLE records (
    record_id           TEXT PRIMARY KEY,         -- camtrap mediaID / dcterms:identifier
    source_path         TEXT NOT NULL,            -- camtrap filePath / dcterms:source
    dataset             TEXT,                     -- dwc:datasetName (NULL: no project folder)
    modality            TEXT NOT NULL CHECK (modality IN
                            ('audio', 'image', 'video', 'raster', 'vector', 'tabular',
                             'document', 'other')),                     -- dcterms:type
    media_format        TEXT NOT NULL,            -- camtrap fileMediatype / dcterms:format
    bytes               INTEGER NOT NULL,
    content_hash        TEXT,
    lat                 REAL,                     -- dwc:decimalLatitude
    lon                 REAL,                     -- dwc:decimalLongitude
    coord_source        TEXT,                     -- dwc:georeferenceSources
    taxon_verbatim      TEXT,                     -- dwc:verbatimIdentification
    taxon               TEXT,                     -- dwc:scientificName
    taxon_rank          TEXT,                     -- dwc:taxonRank
    taxon_gbif_key      TEXT,                     -- dwc:taxonID (GBIF backbone)
    taxon_source        TEXT,                     -- dwc:identificationReferences
    taxon_confidence    TEXT CHECK (taxon_confidence IN ('high', 'medium', 'review', 'unresolved')),
    is_system_file      INTEGER NOT NULL CHECK (is_system_file IN (0, 1)),
    event_time          TEXT,                     -- camtrap timestamp / dwc:eventDate
    time_min            TEXT,
    time_max            TEXT,
    time_source         TEXT NOT NULL CHECK (time_source IN
                            ('filename', 'filename_mmdd', 'exif', 'path', 'path_service',
                             'inventory_extracted_date', 'none')),
    time_precision      TEXT CHECK (time_precision IN
                            ('second', 'minute', 'day', 'date', 'month', 'months', 'year',
                             'years', 'service', 'service_open', 'interval')),
    time_evidence       TEXT,
    time_note           TEXT,
    exif_agrees         INTEGER CHECK (exif_agrees IN (0, 1)),
    exif_time           TEXT,
    time_trusted        INTEGER NOT NULL CHECK (time_trusted IN (0, 1)),
    deployment_id       TEXT REFERENCES deployments(deployment_id),     -- camtrap deploymentID
    site_id             TEXT REFERENCES sites(site_id),                 -- dwc:locationID
    device_id           TEXT,
    is_duplicate        INTEGER NOT NULL CHECK (is_duplicate IN (0, 1)),
    canonical_record_id TEXT REFERENCES records(record_id)
);
CREATE INDEX idx_rec_site ON records(site_id);
CREATE INDEX idx_rec_dep  ON records(deployment_id);
CREATE INDEX idx_rec_mod  ON records(modality);
CREATE INDEX idx_rec_time ON records(event_time);
CREATE INDEX idx_rec_hash ON records(content_hash);

CREATE TABLE record_audio (
    record_id              TEXT PRIMARY KEY REFERENCES records(record_id),
    duration_s_inferred    REAL,
    sample_rate_hz_assumed INTEGER,               -- assumed from the file size
    channels_assumed       INTEGER,
    bit_depth_assumed      INTEGER,
    container              TEXT                   -- dcterms:format
);

CREATE TABLE record_camtrap (
    record_id       TEXT PRIMARY KEY REFERENCES records(record_id),
    camera_id       TEXT,                         -- camtrap cameraID
    zone            TEXT,                         -- canopy / understory
    sequence_number TEXT,                         -- camtrap eventID (sequence)
    equipment       TEXT                          -- camtrap cameraModel
);

-- What a model said. Never written over records.taxon: the classifier's error must stay
-- traceable down to the indicator.
CREATE TABLE detections (
    detection_id   TEXT PRIMARY KEY,              -- camtrap observationID
    record_id      TEXT NOT NULL REFERENCES records(record_id),
    model          TEXT NOT NULL,                 -- camtrap classifiedBy / dwc:identifiedBy
    run            TEXT,                          -- where the run's configuration lives
    start_s        REAL CHECK (start_s >= 0),     -- NULL with end_s: the whole record
    end_s          REAL CHECK (end_s >= start_s),
    taxon          TEXT,                          -- dwc:scientificName (NULL: non-bird class)
    taxon_verbatim TEXT NOT NULL,                 -- the model's own label
    confidence     REAL CHECK (confidence BETWEEN 0 AND 1),  -- camtrap classificationProbability
    detected_at    TEXT,                          -- camtrap classificationTimestamp
    source         TEXT NOT NULL                  -- who ran it: this hub or a contributor
);
CREATE INDEX idx_det_rec   ON detections(record_id);
CREATE INDEX idx_det_taxon ON detections(taxon);

-- What a person said. A review of a detection points to it (detection_id); an
-- annotation made from scratch does not.
CREATE TABLE annotations (
    annotation_id  TEXT PRIMARY KEY,              -- camtrap observationID
    record_id      TEXT NOT NULL REFERENCES records(record_id),
    detection_id   TEXT REFERENCES detections(detection_id),
    start_s        REAL CHECK (start_s >= 0),     -- NULL with end_s: the whole record
    end_s          REAL CHECK (end_s >= start_s),
    taxon          TEXT NOT NULL,                 -- dwc:scientificName
    status         TEXT NOT NULL CHECK (status IN ('present', 'absent', 'uncertain')),  -- dwc:occurrenceStatus
    annotator      TEXT NOT NULL,                 -- dwc:identifiedBy / camtrap classifiedBy
    annotated_at   TEXT,                          -- dwc:dateIdentified / camtrap classificationTimestamp
    protocol       TEXT NOT NULL,                 -- eco:protocolNames
    source         TEXT NOT NULL                  -- dataset the annotation came with
);
CREATE INDEX idx_ann_rec   ON annotations(record_id);
CREATE INDEX idx_ann_taxon ON annotations(taxon);
