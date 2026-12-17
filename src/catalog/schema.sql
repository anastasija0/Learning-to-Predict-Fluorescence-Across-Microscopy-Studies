PRAGMA journal_mode = WAL;   -- lets you query the DB while the pipeline is writing

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '3');   -- catalog/db.py updates it

-- Where files come from: the BioImage Archive study, or a local folder (e.g. Light My Cells 2 data)
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,                         -- 'S-BIAD1047', ...
    kind      TEXT NOT NULL CHECK (kind IN ('bia', 'local')),
    base      TEXT NOT NULL,                            -- study root URL (ends with /) or local folder
    added_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

-- 30 studies for S-BIAD1047; context comes from the archive's Study Component sections
CREATE TABLE IF NOT EXISTS studies (
    study_pk          INTEGER PRIMARY KEY,
    source_id         TEXT NOT NULL REFERENCES sources(source_id),
    study_no          INTEGER NOT NULL,                 -- 24 for Study_24
    component_accno   TEXT,                             -- BioStudies Study Component accno
    attributes_json   TEXT,                             -- that component's attributes
    associations_json TEXT,                             -- links to Biosample / Specimen / Image acquisition sections
    UNIQUE (source_id, study_no)
);

-- One field of view = one training sample (image_X_...)
CREATE TABLE IF NOT EXISTS acquisition_sets (
    set_pk    INTEGER PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id),
    set_no    INTEGER NOT NULL,                         -- the X in image_X_...
    study_pk  INTEGER REFERENCES studies(study_pk),
    split     TEXT CHECK (split IN ('train', 'val', 'test')),
    UNIQUE (source_id, set_no)
);

-- One row per file in a source. Also the pipeline's work queue.
CREATE TABLE IF NOT EXISTS files (
    file_id     INTEGER PRIMARY KEY,
    source_id   TEXT NOT NULL REFERENCES sources(source_id),
    rel_path    TEXT NOT NULL,                          -- path inside the source; same path on Drive
    set_pk      INTEGER REFERENCES acquisition_sets(set_pk),
    study_pk    INTEGER REFERENCES studies(study_pk),
    role        TEXT NOT NULL CHECK (role IN ('input', 'target', 'image', 'aux')),
                -- input = transmitted light, target = fluorescence,
                -- image = TIFF not matching the naming scheme, aux = any other file (JSON, TSV, ...)
    modality    TEXT,                                   -- BF | PC | DIC                            (inputs)
    organelle   TEXT,                                   -- Nucleus | Mitochondria | Tubulin | Actin (targets)
    target_kind TEXT,                                   -- best_focus | mip                         (targets)
    z_index     INTEGER,                                -- (inputs)
    status      TEXT NOT NULL DEFAULT 'pending'
                CHECK (status IN ('pending', 'extracted', 'done', 'failed')),
    attempts    INTEGER NOT NULL DEFAULT 0,
    error       TEXT,
    size_bytes  INTEGER,
    sha256      TEXT,
    location    TEXT,                                   -- rclone path, local path, or NULL = only at the source
    updated_at  TEXT,
    UNIQUE (source_id, rel_path)
);

-- Everything extracted from an image while it was on disk
CREATE TABLE IF NOT EXISTS file_meta (
    file_id      INTEGER PRIMARY KEY REFERENCES files(file_id) ON DELETE CASCADE,
    -- array as stored in the TIFF
    axes TEXT, shape TEXT, dtype TEXT,
    -- OME Pixels
    size_x INTEGER, size_y INTEGER, size_z INTEGER, size_c INTEGER, size_t INTEGER,
    dim_order TEXT, pixel_type TEXT,
    phys_x REAL, phys_y REAL, phys_z REAL,
    phys_x_unit TEXT, phys_y_unit TEXT, phys_z_unit TEXT,
    -- OME Image / Channel / Plane
    image_name TEXT, image_description TEXT, acquired_at TEXT,
    channel_name TEXT, fluor TEXT, illumination TEXT, contrast_method TEXT, acquisition_mode TEXT,
    excitation_wl REAL, emission_wl REAL, wl_unit TEXT,
    exposure_time REAL, exposure_unit TEXT, position_z REAL, the_z INTEGER,
    -- OME Instrument
    microscope_manufacturer TEXT, microscope_model TEXT, microscope_type TEXT,
    objective_manufacturer TEXT, objective_model TEXT,
    objective_mag REAL, objective_na REAL, immersion TEXT, working_distance REAL,
    refractive_index REAL,
    detector_model TEXT, detector_type TEXT,
    focus_z INTEGER,              -- unused (never in the OME-XML): best focus is in the focus table
    -- pixel statistics
    px_min REAL, px_max REAL, px_mean REAL, px_std REAL,
    p1 REAL, p2 REAL, p50 REAL, p99 REAL, p99_8 REAL,
    frac_zero REAL, frac_saturated REAL,
    norm_variance REAL,           -- var / mean, the sharpness measure the dataset used for TL best focus
    ome_xml TEXT,                 -- raw, so anything not parsed above can be extracted later
    extracted_at TEXT
);

-- All key/value metadata: MapAnnotations (dye, taxonomy, focus, ...) and original vendor metadata
CREATE TABLE IF NOT EXISTS file_annotations (
    file_id INTEGER NOT NULL REFERENCES files(file_id) ON DELETE CASCADE,
    kind    TEXT NOT NULL,        -- map | original | comment
    key     TEXT,
    value   TEXT
);

-- Text content of small non-image files (file lists, README, ...)
CREATE TABLE IF NOT EXISTS aux_content (
    file_id INTEGER PRIMARY KEY REFERENCES files(file_id) ON DELETE CASCADE,
    content TEXT
);

-- Raw BioStudies submission JSON and its flattened section tree
CREATE TABLE IF NOT EXISTS submissions (
    source_id  TEXT PRIMARY KEY REFERENCES sources(source_id),
    raw_json   TEXT NOT NULL,
    fetched_at TEXT
);
CREATE TABLE IF NOT EXISTS sections (
    section_pk      INTEGER PRIMARY KEY,
    source_id       TEXT NOT NULL REFERENCES sources(source_id),
    accno           TEXT,
    type            TEXT,
    parent_pk       INTEGER REFERENCES sections(section_pk),
    attributes_json TEXT
);

-- Best-focus z of each channel of each field of view, from the organisers' Study_XX_best_focus.tsv
-- (Light My Cells 2 share, Study_info_filenames_and_optimal_focus_V3.zip). Fields of view are numbered alike in
-- LMC1 and LMC2, so it serves both sources. Filled by catalog/focus.py (python -m catalog.focus).
CREATE TABLE IF NOT EXISTS focus (
    study_no INTEGER NOT NULL,
    set_no   INTEGER NOT NULL,                          -- the X in image_X_...
    channel  TEXT NOT NULL,                             -- BF | PC | DIC | Nucleus | Mitochondria | Tubulin | Actin
    best_z   INTEGER,                                   -- NULL: not given, or only placeholder zeros for the study
    n_z      INTEGER,                                   -- slices in the stack
    PRIMARY KEY (study_no, set_no, channel)
);

CREATE INDEX IF NOT EXISTS idx_files_status  ON files(status);
CREATE INDEX IF NOT EXISTS idx_files_set     ON files(set_pk);
CREATE INDEX IF NOT EXISTS idx_files_study   ON files(study_pk);
CREATE INDEX IF NOT EXISTS idx_files_role    ON files(role, modality, organelle);
CREATE INDEX IF NOT EXISTS idx_files_sha     ON files(sha256);
CREATE INDEX IF NOT EXISTS idx_sets_study    ON acquisition_sets(study_pk);
CREATE INDEX IF NOT EXISTS idx_ann_file      ON file_annotations(file_id);
CREATE INDEX IF NOT EXISTS idx_ann_key       ON file_annotations(key);
CREATE INDEX IF NOT EXISTS idx_sections_type ON sections(source_id, type);

-- Views are in views.sql: catalog/db.py recreates them whenever that file changes.
