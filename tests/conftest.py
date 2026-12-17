"""A small catalog with images, built like the real one (data/lmc.db + OME-TIFFs), for the tests.

    S-BIAD1047 (LMC1)  Files/Images/Study_N/image_X_<BF|PC|DIC>_z<k>.ome.tiff, single best-focus targets
                       studies 1-4; study 4 has a blank input slice
    LMC_2026  (LMC2)   Study_NN.zip/Study_NN/..., z-stack targets image_X_Nucleus_z<k>.ome.tiff
                       field of view 0 of study 1 again (the LMC1 data inside LMC2), studies 31-32
    best_focus.tsv     studies 1, 4 (placeholder zeros for BF) and 31 (field of view 102 missing)
    partial labels     every field of view has a Nucleus target; fields of view 0, 1 (study 1) and 3 (study 2) also
                       a Mitochondria target, field of view 100 (LMC2) a Tubulin z-stack (sharpest at z 4)

Images are deflate-compressed in 16-row strips, as the dataset's.
"""
from __future__ import annotations

import os

for _name in [n for n in os.environ if n.startswith(("LMC_", "LMC2_"))]:   # this machine's settings and .env
    del os.environ[_name]                                                   # don't apply to the tests
os.environ["LMC_ENV_FILE"] = "none"

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tifffile  # noqa: E402

from catalog.db import connect  # noqa: E402
from scraping.extract.stats import pixel_stats  # noqa: E402

NZ = 5
STUDIES = {   # study: (source, modality, shape, pixel size, z step, label, cell line, fields of view)
    1: ("S-BIAD1047", "BF", (128, 128), 0.1, 0.5, "Hoechst ", "HeLa", [0, 1, 2]),
    2: ("S-BIAD1047", "PC", (128, 160), 0.065, 0.3, "DAPI", "U2OS", [3, 4, 5]),
    3: ("S-BIAD1047", "DIC", (96, 96), 0.16, 1.0, "hoechst", "HeLa", [6, 7, 8]),
    4: ("S-BIAD1047", "BF", (128, 128), 0.1, 0.5, "SiR DNA-647", "MDCK", [9, 10, 11]),
    31: ("LMC_2026", "BF", (128, 128), 0.1, 0.25, "H2B-GFP", "U2OS", [100, 101, 102]),
    32: ("LMC_2026", "PC", (112, 128), 0.08, 0.25, "DAPI", "HeLa", [103, 104]),
}
TARGET_BEST = {100: 1, 101: 3}        # Nucleus best z of LMC2 fields of view in the focus table (102: not given)
SHARPEST_102 = 3                      # field of view 102's sharpest target slice (the fallback)
MITO_FOVS = {0, 1, 3}                 # LMC1 fields of view with a Mitochondria target too
TUBULIN_FOVS = {100: 4}               # LMC2 field of view with a Tubulin z-stack: its sharpest slice
FOCUS_TSV = {
    1: "image_id\tBF_best_z\tNucleus_best_z\tnZ\n0\t2.0\t1\t5\n1\t3\t2\t5\n2\t1\t\t5\n",
    4: "image_id\tNucleus_best_z\tBF_best_z\tnZ\n9\t2\t0\t5\n10\t2\t0\t5\n11\t1\t0\t5\n",   # BF: placeholder zeros
    31: "image_id\tBF_best_z\tNucleus_best_z\tNucleus_nZ\tnZ\n100\t2\t1\t5\t5\n101\t2\t3\t5\t5\n",
}


def _blobs(shape, rng, n=6):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    out = np.zeros(shape)
    for _ in range(n):
        cy, cx = rng.integers(0, shape[0]), rng.integers(0, shape[1])
        out += np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 60.0)
    return out


def _write(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, arr, compression="zlib", rowsperstrip=16)


class Catalog:
    def __init__(self, root):
        self.root, self.db = root, root / "lmc.db"
        self.con = connect(self.db)
        self.studies, self.sets = {}, {}

    def source(self, source_id, kind, base):
        self.con.execute("INSERT OR IGNORE INTO sources (source_id, kind, base) VALUES (?, ?, ?)", (source_id, kind, base))

    def _study(self, source, study_no):
        if (source, study_no) not in self.studies:
            cur = self.con.execute("INSERT INTO studies (source_id, study_no) VALUES (?, ?)", (source, study_no))
            self.studies[(source, study_no)] = cur.lastrowid
        return self.studies[(source, study_no)]

    def _set(self, source, set_no, study_pk):
        if (source, set_no) not in self.sets:
            cur = self.con.execute("INSERT INTO acquisition_sets (source_id, set_no, study_pk) VALUES (?, ?, ?)",
                                   (source, set_no, study_pk))
            self.sets[(source, set_no)] = cur.lastrowid
        return self.sets[(source, set_no)]

    def add(self, source, rel, study_no, set_no, role, arr, meta, modality=None, organelle=None, z=None,
            cell_line=None):
        path = self.root / "images" / source / rel
        _write(path, arr)
        study_pk = self._study(source, study_no)
        cur = self.con.execute(
            """INSERT INTO files (source_id, rel_path, set_pk, study_pk, role, modality, organelle, target_kind,
                                  z_index, status, location) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'done', ?)""",
            (source, rel, self._set(source, set_no, study_pk), study_pk, role, modality, organelle,
             "best_focus" if role == "target" and z is None else None, z, str(path)))
        fields = {**pixel_stats(arr), **meta, "size_y": arr.shape[0], "size_x": arr.shape[1]}
        self.con.execute(f"INSERT INTO file_meta (file_id, {', '.join(fields)}) VALUES (?{', ?' * len(fields)})",
                         [cur.lastrowid, *fields.values()])
        if cell_line:
            self.con.execute("INSERT INTO file_annotations (file_id, kind, key, value) VALUES (?, 'map', ?, ?)",
                             (cur.lastrowid, "biological_entity", f" {cell_line} "))
        return path

    def aux(self, source, rel, text):
        cur = self.con.execute("INSERT INTO files (source_id, rel_path, role, status) VALUES (?, ?, 'aux', 'done')",
                               (source, rel))
        self.con.execute("INSERT INTO aux_content (file_id, content) VALUES (?, ?)", (cur.lastrowid, text))


def build(root):
    rng = np.random.default_rng(0)
    cat = Catalog(root)
    cat.source("S-BIAD1047", "bia", "https://example.org/S-BIAD1047/")
    cat.source("LMC_2026", "local", str(root / "images" / "LMC_2026"))
    fovs = [(s, x) for s, spec in STUDIES.items() for x in spec[7]] + [(1, 0)]   # (1, 0) again, in LMC2
    for n, (study, set_no) in enumerate(fovs):
        source, modality, shape, px, dz, label, cell, _ = STUDIES[study]
        if n == len(fovs) - 1:
            source = "LMC_2026"
        lmc2 = source == "LMC_2026"
        prefix = f"Study_{study:02d}.zip/Study_{study:02d}/" if lmc2 else f"Files/Images/Study_{study}/"
        meta = dict(phys_x=px, phys_y=px, phys_z=dz, objective_mag=60.0, objective_na=1.4, immersion="Oil",
                    microscope_model=f"Scope {study}")
        nuclei = _blobs(shape, rng)
        if lmc2:                                          # a target z-stack, sharpest at its best focus
            best = TARGET_BEST.get(set_no, SHARPEST_102 if set_no == 102 else 2)
            for z in range(NZ):
                sharp = np.exp(-((z - best) ** 2) / 1.5)
                arr = (nuclei * 3000 * sharp + 200 * (1 - sharp) + rng.normal(100, 5, shape)).clip(0)
                cat.add(source, f"{prefix}image_{set_no}_Nucleus_z{z}.ome.tiff", study, set_no, "target",
                        arr.astype(np.uint16), {**meta, "fluor": label}, organelle="Nucleus", z=z, cell_line=cell)
            if set_no in TUBULIN_FOVS:
                fibres = _blobs(shape, rng, n=12)
                for z in range(NZ):
                    sharp = np.exp(-((z - TUBULIN_FOVS[set_no]) ** 2) / 1.5)
                    arr = (fibres * 2000 * sharp + 150 * (1 - sharp) + rng.normal(100, 5, shape)).clip(0)
                    cat.add(source, f"{prefix}image_{set_no}_Tubulin_z{z}.ome.tiff", study, set_no, "target",
                            arr.astype(np.uint16), {**meta, "fluor": "SiR-Tubulin"}, organelle="Tubulin", z=z,
                            cell_line=cell)
        else:
            arr = (nuclei * 3000 + rng.normal(100, 10, shape)).clip(0).astype(np.uint16)
            cat.add(source, f"{prefix}image_{set_no}_Nucleus.ome.tiff", study, set_no, "target", arr,
                    {**meta, "fluor": label}, organelle="Nucleus", cell_line=cell)
            if set_no in MITO_FOVS:
                mito = (_blobs(shape, rng, n=20) * 1500 + rng.normal(200, 10, shape)).clip(0).astype(np.uint16)
                cat.add(source, f"{prefix}image_{set_no}_Mitochondria.ome.tiff", study, set_no, "target", mito,
                        {**meta, "fluor": "MitoTracker Red"}, organelle="Mitochondria", cell_line=cell)
        for z in range(NZ):
            arr = (nuclei * 800 * (1 + 0.1 * z) + rng.normal(500, 30, shape)).clip(0).astype(np.uint16)
            if (study, set_no, z) == (4, 9, 0):
                arr = np.zeros(shape, np.uint16)          # a blank frame (like study 29)
            cat.add(source, f"{prefix}image_{set_no}_{modality}_z{z}.ome.tiff", study, set_no, "input", arr,
                    {**meta, "fluor": modality}, modality=modality, z=z, cell_line=cell)
    for study, text in FOCUS_TSV.items():
        cat.aux("LMC_2026", "Study_info_filenames_and_optimal_focus_V3.zip/Study_info_filenames_and_optimal focus/"
                            f"Study_{study:02d}_best_focus.tsv", text)
    cat.con.commit()
    cat.con.close()
    return cat.db


@pytest.fixture(scope="session")
def catalog_db(tmp_path_factory):
    """Path of a fresh synthetic catalog (shared by the tests: they must not change it)."""
    return build(tmp_path_factory.mktemp("catalog"))
