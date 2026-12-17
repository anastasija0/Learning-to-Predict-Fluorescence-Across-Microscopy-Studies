"""The EDA report: catalog-only numbers, both datasets, statistics and foreground read from the images, the cache."""
import argparse
import json
import shutil
import sqlite3
import sys

try:                      # on Windows, torch fails to load its DLLs once pandas has (WinError 1114), and the
    import torch  # noqa: F401   training tests import torch after this module: load it first
except ImportError:
    pass
import pandas as pd  # noqa: E402

from eda import collect as C
from eda import report as R
from eda import summarize as S
from training import config as config_mod


def make_cfg(tmp_path, catalog_db, dataset="S-BIAD1047", **over):
    path = tmp_path / "c.db"
    if not path.exists():
        shutil.copy(catalog_db, path)
    args = argparse.Namespace(**{f.name: None for f in config_mod.fields(config_mod.Config)}, config=None)
    cfg = config_mod.from_args(args)
    cfg.db_path, cfg.dataset, cfg.train_tile, cfg.train_stride = str(path), dataset, 64, 32
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def quiet(*_):
    pass


def test_catalog_numbers_of_lmc1(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db)
    df, counts = C.collect(cfg, tmp_path, with_foreground=False, log=quiet)
    summary, studies, flags = S.summarize(df, counts, cfg.dataset, {})
    o = summary["overview"]
    assert (o["studies"], o["fovs"], o["training_targets"]) == (4, 12, 15)          # 12 nuclei + 3 mitochondria
    assert summary["by_modality"]["BF"]["studies"] == [1, 4] and summary["by_modality"]["BF"]["share_of_inputs"] == 0.5
    assert summary["by_organelle"]["Mitochondria"]["fovs"] == 3
    assert summary["organelle_combinations"] == {"Nucleus": 9, "Mitochondria+Nucleus": 3}
    s1 = summary["studies"]["1"]
    assert s1["modalities"] == {"BF": 1.0} and s1["organelles"]["Mitochondria"]["share_of_fovs"] == round(2 / 3, 4)
    assert s1["organelles"]["Nucleus"]["labels"] == {"hoechst": 3} and s1["cell_line"] == {"HeLa": 20}
    assert s1["input_slices_per_stack"]["median"] == 5 and s1["pixel_size_um"] == {"0.1": 20}
    blank = flags[flags["reason"] == "blank"]
    assert list(zip(blank["study"], blank["fov"], blank["z"])) == [(4, 9, 0.0)]       # the blank frame of study 4
    assert summary["consistency"]["incomplete_stacks"]["count"] == 0
    assert list(studies["study"]) == [1, 2, 3, 4] and studies["Mitochondria_fovs"].sum() == 3


def test_lmc2_training_targets_are_the_best_focus_slices(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db, dataset="LMC_2026")
    df, counts = C.collect(cfg, tmp_path, with_foreground=False, log=quiet)
    tt = df[df["training_target"]]
    best = {(int(f), o): int(z) for f, o, z in zip(tt["fov"], tt["organelle"], tt["z"])}
    # focus table: 100 -> 1, 101 -> 3, LMC1's FOV 0 -> 1; the others (102, study 32, tubulin): the sharpest slice
    assert best == {(0, "Nucleus"): 1, (100, "Nucleus"): 1, (101, "Nucleus"): 3, (102, "Nucleus"): 3,
                    (103, "Nucleus"): 2, (104, "Nucleus"): 2, (100, "Tubulin"): 4}
    summary, _, _ = S.summarize(df, counts, cfg.dataset, {})
    assert summary["overview"]["target_images"] == 5 * len(best)                      # 5-slice target stacks
    assert summary["focus"]["Nucleus"]["focus_known"] == 3
    agree = summary["focus"]["Nucleus"]["sharpest_vs_focus"]          # FOV 0's stack is sharpest at 2, its table
    assert (agree["compared"], agree["same"], agree["within_1"]) == (3, 2, 3)       # says 1: one disagreement


def test_statistics_and_foreground_from_the_images_and_the_cache(tmp_path, catalog_db):
    cfg = make_cfg(tmp_path, catalog_db)
    con = sqlite3.connect(cfg.db_path)                    # forget the statistics of study 2
    con.execute("""UPDATE file_meta SET p2 = NULL, p99_8 = NULL, px_std = NULL WHERE file_id IN
                   (SELECT f.file_id FROM files f JOIN studies s ON s.study_pk = f.study_pk WHERE s.study_no = 2)""")
    con.commit()
    con.close()
    out = tmp_path / "eda"
    out.mkdir()
    df, _ = C.collect(cfg, out, compute_missing=True, log=quiet)
    s2 = df[df["study"] == 2]
    assert (s2["stats_source"] == "computed").all() and s2["p2"].notna().all()
    tt = df[df["training_target"]]
    assert tt["tiles"].notna().all() and (tt["tiles_kept"] <= tt["tiles"]).all()
    assert tt["otsu"].between(0, 1).all()
    assert C.plan_jobs(df, C.read_cache(out / "cache.jsonl"), cfg, True, True) == []   # all in the cache
    cfg.fg_thresh = 0.5                                    # other settings: the foreground is measured again
    jobs = C.plan_jobs(df, C.read_cache(out / "cache.jsonl"), cfg, True, True)
    assert len(jobs) == len(tt) and not any(j["stats"] for j in jobs)
    sampled = C.plan_jobs(df, {}, cfg, True, True, sample=1)    # only the targets still need reading
    assert len(sampled) == tt.groupby(["study", "channel"]).ngroups


def test_the_command_writes_its_files(tmp_path, catalog_db, monkeypatch, capsys):
    cfg = make_cfg(tmp_path, catalog_db)
    monkeypatch.setattr(sys, "argv", ["eda.report", "--dataset", "lmc1", "--db-path", cfg.db_path,
                                      "--train-tile", "64", "--train-stride", "32", "--patch-size", "64", "--workers", "1",
                                      "--out", str(tmp_path / "eda")])
    R.main()
    folder = tmp_path / "eda" / "S-BIAD1047"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    assert summary["coverage"]["training_targets_foreground_measured"] == 15
    assert summary["foreground"]["Nucleus"]["measured"] == 12
    images = pd.read_csv(folder / "images.csv")
    assert len(images) == summary["overview"]["input_images"] + summary["overview"]["target_images"]
    assert "blank" in set(pd.read_csv(folder / "flags.csv")["reason"])
    assert "S-BIAD1047: 4 studies" in capsys.readouterr().out
