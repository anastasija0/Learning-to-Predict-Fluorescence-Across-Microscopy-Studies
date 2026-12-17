-- Views of the catalog. catalog/db.py drops and recreates every view whenever this file changes (it keeps a hash
-- of it in meta), so edits here reach existing databases. Tables are in schema.sql.

CREATE VIEW file_meta_um AS
SELECT file_meta.*,
  phys_x * CASE lower(coalesce(phys_x_unit, 'µm'))
    WHEN 'µm' THEN 1 WHEN 'μm' THEN 1 WHEN 'um' THEN 1 WHEN 'nm' THEN 0.001
    WHEN 'mm' THEN 1000 WHEN 'm' THEN 1000000 END AS phys_x_um,
  phys_y * CASE lower(coalesce(phys_y_unit, 'µm'))
    WHEN 'µm' THEN 1 WHEN 'μm' THEN 1 WHEN 'um' THEN 1 WHEN 'nm' THEN 0.001
    WHEN 'mm' THEN 1000 WHEN 'm' THEN 1000000 END AS phys_y_um,
  phys_z * CASE lower(coalesce(phys_z_unit, 'µm'))
    WHEN 'µm' THEN 1 WHEN 'μm' THEN 1 WHEN 'um' THEN 1 WHEN 'nm' THEN 0.001
    WHEN 'mm' THEN 1000 WHEN 'm' THEN 1000000 END AS phys_z_um
FROM file_meta;

-- Per acquisition set: what it contains. The has_* flags are the loss masks for partial labels.
CREATE VIEW set_summary AS
SELECT a.set_pk, a.source_id, a.set_no, st.study_no, a.split,
       group_concat(DISTINCT f.modality)         AS modalities,
       sum(f.role = 'input')                     AS n_inputs,
       sum(f.role = 'target')                    AS n_targets,
       coalesce(max(f.organelle = 'Nucleus'), 0)      AS has_nucleus,
       coalesce(max(f.organelle = 'Mitochondria'), 0) AS has_mito,
       coalesce(max(f.organelle = 'Tubulin'), 0)      AS has_tubulin,
       coalesce(max(f.organelle = 'Actin'), 0)        AS has_actin
FROM acquisition_sets a
LEFT JOIN studies st ON st.study_pk = a.study_pk
LEFT JOIN files f    ON f.set_pk = a.set_pk
GROUP BY a.set_pk;

-- One row per file with everything you'd filter on.
--   focus_z  best-focus z of the file's channel in its field of view (focus table); dz = z_index - focus_z
--   label    the fluorophore, cleaned (fluor as stored has case / trailing-space variants: 'Hoechst ', 'Mitotracker Red')
CREATE VIEW catalog AS
SELECT f.file_id, f.source_id, f.rel_path,
       f.source_id || '/' || f.rel_path AS drive_path,
       CASE src.kind WHEN 'bia' THEN src.base || f.rel_path
                     ELSE src.base || '/' || f.rel_path END AS source_url,
       f.role, f.modality, f.organelle, f.target_kind, f.z_index,
       f.z_index - fo.best_z AS dz,
       st.study_no, a.set_no, f.set_pk, a.split,
       f.status, f.attempts, f.error, f.location, f.size_bytes, f.sha256,
       m.size_x, m.size_y, m.dtype, m.phys_x, m.phys_y, m.phys_x_unit, m.phys_z,
       m.channel_name, m.fluor, lower(trim(m.fluor)) AS label, m.objective_mag, m.objective_na, m.immersion,
       m.microscope_model, fo.best_z AS focus_z, fo.n_z, m.p2, m.p99_8, m.px_mean, m.px_std, m.norm_variance,
       s.has_nucleus, s.has_mito, s.has_tubulin, s.has_actin
FROM files f
JOIN sources src            ON src.source_id = f.source_id
LEFT JOIN studies st        ON st.study_pk = f.study_pk
LEFT JOIN acquisition_sets a ON a.set_pk = f.set_pk
LEFT JOIN file_meta m       ON m.file_id = f.file_id
LEFT JOIN focus fo          ON fo.study_no = st.study_no AND fo.set_no = a.set_no
                           AND fo.channel = coalesce(f.modality, f.organelle)
LEFT JOIN set_summary s     ON s.set_pk = f.set_pk;

-- The sharpest slice (highest normalised variance) of each channel's z-stack in each field of view: the fallback
-- best focus where the focus table has none.
CREATE VIEW sharpest_slice AS
SELECT set_pk, channel, file_id, z_index
FROM (SELECT f.set_pk, coalesce(f.modality, f.organelle) AS channel, f.file_id, f.z_index,
             row_number() OVER (PARTITION BY f.set_pk, coalesce(f.modality, f.organelle)
                                ORDER BY m.norm_variance DESC, f.z_index) AS rank
      FROM files f JOIN file_meta m ON m.file_id = f.file_id
      WHERE f.z_index IS NOT NULL AND m.norm_variance IS NOT NULL)
WHERE rank = 1;

-- Every (input slice, target) training pair, with what training may use. One row per input slice and organelle.
-- The target is LMC1's best-focus image (target_z NULL) or, for LMC2's target z-stacks, the slice at the organelle's
-- best focus (focus table, else the sharpest slice).
--   defocus_um   distance of the input slice from the TARGET's focal plane: (z - target focus z) * z step
--   input_best_z best focus of the transmitted-light stack itself (focus table only)
--   *_p1 ...     percentiles stored by the scraper (whole image), *_std its standard deviation
CREATE VIEW train_pairs AS
SELECT i.source_id, st.study_no, a.set_no, i.modality, i.z_index AS z, t.organelle, t.z_index AS target_z,
       i.file_id AS input_file_id, i.rel_path AS input_rel, i.location AS input_location,
       t.file_id AS target_file_id, t.rel_path AS target_rel, t.location AS target_location,
       fi.best_z AS input_best_z, ft.best_z AS target_best_z, coalesce(fi.n_z, ft.n_z) AS n_z,
       (i.z_index - coalesce(ft.best_z, t.z_index)) * mi.phys_z_um AS defocus_um,
       mi.phys_x_um AS pixel_size, mi.phys_z_um AS z_step,
       mi.objective_mag, mi.objective_na, mi.immersion, mi.microscope_model,
       lower(trim(mt.fluor)) AS label,
       (SELECT trim(c.value) FROM file_annotations c
        WHERE c.file_id = i.file_id AND c.kind = 'map' AND c.key = 'biological_entity' LIMIT 1) AS cell_line,
       mi.norm_variance AS input_sharpness,
       mi.size_x AS width, mi.size_y AS height,
       mi.px_std AS input_std, mi.p1 AS input_p1, mi.p2 AS input_p2, mi.p50 AS input_p50,
       mi.p99 AS input_p99, mi.p99_8 AS input_p99_8,
       mt.px_std AS target_std, mt.p1 AS target_p1, mt.p2 AS target_p2, mt.p50 AS target_p50,
       mt.p99 AS target_p99, mt.p99_8 AS target_p99_8,
       EXISTS (SELECT 1 FROM files x WHERE x.set_pk = i.set_pk AND x.study_pk = i.study_pk AND x.organelle = 'Nucleus')      AS has_nucleus,
       EXISTS (SELECT 1 FROM files x WHERE x.set_pk = i.set_pk AND x.study_pk = i.study_pk AND x.organelle = 'Mitochondria') AS has_mito,
       EXISTS (SELECT 1 FROM files x WHERE x.set_pk = i.set_pk AND x.study_pk = i.study_pk AND x.organelle = 'Tubulin')      AS has_tubulin,
       EXISTS (SELECT 1 FROM files x WHERE x.set_pk = i.set_pk AND x.study_pk = i.study_pk AND x.organelle = 'Actin')        AS has_actin
FROM files i
JOIN acquisition_sets a  ON a.set_pk = i.set_pk
JOIN studies st          ON st.study_pk = i.study_pk
JOIN files t             ON t.set_pk = i.set_pk AND t.study_pk = i.study_pk AND t.role = 'target'
LEFT JOIN focus fi       ON fi.study_no = st.study_no AND fi.set_no = a.set_no AND fi.channel = i.modality
LEFT JOIN focus ft       ON ft.study_no = st.study_no AND ft.set_no = a.set_no AND ft.channel = t.organelle
LEFT JOIN file_meta_um mi ON mi.file_id = i.file_id
LEFT JOIN file_meta mt   ON mt.file_id = t.file_id
WHERE i.role = 'input'
  -- the sharpest slice (as the sharpest_slice view) is looked up only for target z-stacks (LMC2) without a focus
  -- entry, among the files of that field of view: joining the whole sharpest_slice view instead made SQLite scan
  -- all of it for every pair (minutes on the server's catalog with LMC2, even for LMC1 runs)
  AND (t.z_index IS NULL OR t.z_index = coalesce(ft.best_z,
        (SELECT f.z_index FROM files f JOIN file_meta m ON m.file_id = f.file_id
         WHERE f.set_pk = t.set_pk AND f.study_pk = t.study_pk AND coalesce(f.modality, f.organelle) = t.organelle
           AND f.z_index IS NOT NULL AND m.norm_variance IS NOT NULL
         ORDER BY m.norm_variance DESC, f.z_index LIMIT 1)));

-- Per study: size and technical heterogeneity
CREATE VIEW study_summary AS
SELECT st.study_pk, st.source_id, st.study_no,
       count(DISTINCT f.set_pk)                  AS n_sets,
       count(f.file_id)                          AS n_files,
       group_concat(DISTINCT f.modality)         AS modalities,
       group_concat(DISTINCT f.organelle)        AS organelles,
       group_concat(DISTINCT m.microscope_model) AS microscopes,
       min(m.objective_mag) AS mag_min, max(m.objective_mag) AS mag_max,
       min(m.phys_x_um)     AS px_size_min, max(m.phys_x_um) AS px_size_max
FROM studies st
LEFT JOIN files f     ON f.study_pk = st.study_pk
LEFT JOIN file_meta_um m ON m.file_id = f.file_id
GROUP BY st.study_pk;

-- Which annotation keys exist (use it to check where focus / dye / taxonomy are stored)
CREATE VIEW annotation_keys AS
SELECT kind, key, count(*) AS n, count(DISTINCT value) AS n_values, min(value) AS example
FROM file_annotations
GROUP BY kind, key;

CREATE VIEW progress AS
SELECT source_id, role, status, count(*) AS n, sum(size_bytes) AS bytes
FROM files
GROUP BY source_id, role, status;

-- The same file present in more than one place (e.g. LMC1 data inside LMC2)
CREATE VIEW duplicates AS
SELECT sha256, count(*) AS n, group_concat(source_id || '/' || rel_path, ' | ') AS paths
FROM files
WHERE sha256 IS NOT NULL
GROUP BY sha256
HAVING count(*) > 1;
