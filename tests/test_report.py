"""reporting: reports of a run folder, a cross-validation folder and several folders compared, from synthetic folders
written as training.train / training.cv write them. The PDF is compiled only where Tectonic is installed."""
import csv
import json
import random

import pytest
import yaml

pytest.importorskip("matplotlib")

from reporting import collect, latex, report  # noqa: E402

ORGS = ["Nucleus", "Mitochondria", "Tubulin", "Actin"]
TEST_STUDIES = {3: "BF", 10: "BF", 78: "PC"}
VAL_STUDIES = {13: "PC", 19: "DIC"}
CONFIG = {
    "run": {"run_name": "lmc2_tiny", "out_dir": "/scratch/someone/runs"},
    "data": {"dataset": "LMC_2026", "organelles": ORGS, "z_mode": "all", "index": "lmdb"},
    "model": {"arch": "unet", "equivariant": False, "ngf": 64, "loss_l1": 1.0, "loss_ssim": 0.0, "loss_pcc": 0.0},
    "training": {"epochs": 3, "epochs_decay": 3, "lr": 0.0002, "lr_policy": "linear", "batch_size": 16},
    "split": {"group_by": "study", "stratify_by": ["modality"], "folds": 5, "pin": {"train": [25, 26]}, "seed": 42},
    "evaluation": {"eval_pairs": 600, "eval_z_mode": "all"},
}


def ts(minute):
    return f"2026-12-03 16:{minute:02d}:00"


def write_eval(folder, split, studies, rng, quality, checkpoint="best (epoch 5)"):
    folder.mkdir(parents=True)
    rows = []
    for study, modality in studies.items():
        for i in range(4):
            for o in ORGS:
                ssim = min(0.95, max(0.05, quality + rng.uniform(-0.2, 0.2) - (0.3 if study == 3 else 0)))
                rows.append({"key": f"Study_{study}/image_{i}_{modality}_z0", "study": study, "modality": modality,
                             "z": 0, "ssim": round(ssim, 4), "pcc": round(min(0.99, ssim + 0.05), 4),
                             "mae": 0.1, "ed": 300.0, "cd": 0.2, "baseline_ssim": 0.1, "baseline_pcc": 0.05,
                             "organelle": o, "focus_band": "<=1um"})
    with open(folder / "per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder / "metrics.json").write_text(json.dumps({"checkpoint": checkpoint, "split": split, "organelles": ORGS,
                                                     "model": {"n": len(rows), "ssim": quality, "pcc": quality}}))
    (folder / "panels").mkdir()
    write_png(folder / "panels" / "Study_10_image_0_BF_z0_Nucleus.png")


def write_png(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.imshow([[0, 1], [1, 0]], cmap="gray")
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def write_run(parent, fold, quality=0.6, epochs=6, finished=True, loss_ssim=0.0, seed=0):
    """A run folder as training.train writes it (with its evaluations)."""
    rng = random.Random(seed * 10 + fold)
    run = parent / f"unet_lmc2_tiny_fold{fold}_20261203-16{fold:02d}00"
    run.mkdir(parents=True)
    cfg = json.loads(json.dumps(CONFIG))
    cfg["model"]["loss_ssim"] = loss_ssim
    cfg["split"]["fold"] = fold
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    (run / "run_info.json").write_text(json.dumps([{"host": "pod-0", "gpu": "A100", "git_commit": "abcdef123456",
                                                    "git_dirty": False}]))
    lines = [f"{ts(0)}  new run: {run}",
             f"{ts(0)}  model: unet: U-Net depth 8 (10.20M params) with 4 output channels, loss L1, device cuda",
             f"{ts(0)}  training epochs 1..{epochs}: 10 iterations of 16 patches per epoch"]
    header = ["epoch", "lr", "loss_rec", "val_ssim", "val_pcc", "val_whole_ssim", "val_whole_pcc", "val_whole_ssim_pcc",
              "sec"]
    csv_rows = []
    for e in range(1, epochs + 1):
        v = quality - 0.1 + 0.1 * e / epochs
        whole = " | ".join(f"{o}: ssim {v - 0.02 * j:.3f} pcc {v + 0.01 * j:.3f}" for j, o in enumerate(ORGS))
        lines.append(f"{ts(e)}    whole images: {whole}")
        lines.append(f"{ts(e)}  epoch {e}/{epochs}  lr 0.0002  loss_rec {0.3 - 0.01 * e:.4f}  val_ssim {v:.4f}  "
                     f"val_pcc {v:.4f}  val_whole_ssim_pcc {v:.4f}")
        csv_rows.append([e, 0.0002, 0.3 - 0.01 * e, v, v, v, v, v, 60.0])
    with open(run / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(csv_rows)
    (run / "samples").mkdir()
    write_png(run / "samples" / f"epoch_{epochs:03d}.png")
    (run / "split.json").write_text(json.dumps({
        "how": f"by study, stratified by modality; fold {fold} of 5 is val",
        "sets": {"train": {"inputs": 1000, "share": 0.9, "fovs": 50, "studies": [1, 2, 25, 26],
                           "targets": {o: 500 for o in ORGS}},
                 "val": {"inputs": 60, "share": 0.05, "fovs": 4, "studies": list(VAL_STUDIES),
                         "targets": {o: 30 for o in ORGS}},
                 "test": {"inputs": 60, "share": 0.05, "fovs": 4, "studies": list(TEST_STUDIES),
                          "targets": {o: 30 for o in ORGS}}},
        "studies": [{"study": s, "n_inputs": 30, "n_fov": 2, "modalities": m, "split": "test"}
                    for s, m in TEST_STUDIES.items()]
        + [{"study": s, "n_inputs": 30, "n_fov": 2, "modalities": m, "split": "val"} for s, m in VAL_STUDIES.items()]}))
    if finished:
        (run / "summary.json").write_text(json.dumps({"arch": "unet", "fold": fold, "best_epoch": epochs - 1,
                                                      "best_value": quality, "epochs_run": epochs}))
        write_eval(run / "eval_best", "test", TEST_STUDIES, rng, quality)
        write_eval(run / "eval_best_val", "val", VAL_STUDIES, rng, quality + 0.02)
        lines.append(f"{ts(50)}  evaluation (best): test")
        lines.append(f"{ts(55)}  done")
    (run / "log.txt").write_text("\n".join(lines) + "\n")
    return run


def write_cv(parent, name, folds=(0, 1), quality=0.6, loss_ssim=0.0, unfinished=()):
    cv = parent / name
    cv.mkdir(parents=True)
    (cv / "config.yaml").write_text(yaml.safe_dump({**CONFIG, "model": {**CONFIG["model"], "loss_ssim": loss_ssim}}))
    (cv / "folds.json").write_text(json.dumps({str(f): {"val_studies": list(VAL_STUDIES), "test_studies":
                                                        list(TEST_STUDIES), "train_inputs": 1000, "val_inputs": 60,
                                                        "test_inputs": 60} for f in range(5)}))
    (cv / "logs").mkdir()
    (cv / "cv_log.txt").write_text(f"{ts(0)}  cross-validation in {cv}: unet x folds {list(folds)}, 2 at a time\n"
                                   + "".join(f"{ts(1)}  start unet_fold{f} on GPU 0\n" for f in folds))
    for f in folds:
        write_run(cv, f, quality + 0.01 * f, finished=f not in unfinished, loss_ssim=loss_ssim, seed=len(name))
    return cv


# ----------------------------------------------------------------------------------------------------- reading

def test_a_run_folder_is_read_from_its_files(tmp_path):
    run = collect.read_run(write_run(tmp_path, 0, quality=0.6))
    assert run.fold == 0 and run.finished and run.status == "finished"
    assert [e["epoch"] for e in run.epochs] == [1, 2, 3, 4, 5, 6]
    assert run.epochs[0]["whole_ssim_Nucleus"] == pytest.approx(0.517)          # from the log's "whole images:" line
    assert run.best == (5, 0.6)                                                  # summary.json
    assert run.eval("test").name == "eval_best" and run.eval("validation").name == "eval_best_val"
    assert set(run.eval("test").organelles()) == set(ORGS)
    assert run.split["sets"]["test"]["studies"] == list(TEST_STUDIES)            # split.json
    assert run.info[0]["gpu"] == "A100" and run.config["split.fold"] == 0


def test_a_cv_folder_keeps_its_folds_and_runs(tmp_path):
    cv = collect.read_cv(write_cv(tmp_path, "cv_a", folds=(0, 1, 2), unfinished=(2,)))
    assert sorted(r.fold for r in cv.runs) == [0, 1, 2]
    assert cv.planned_folds() == [0, 1, 2]
    assert sorted(cv.folds) == ["0", "1", "2", "3", "4"]                         # folds.json
    assert not [r for r in cv.runs if r.fold == 2][0].finished


# ----------------------------------------------------------------------------------------------------- LaTeX

def test_tables_bold_the_best_per_column_and_per_row():
    doc = latex.Doc("t")
    doc.table(["x", "a", "b"], [["r1", 0.1, 0.9], ["r2", 0.5, 0.2]], best={1: "max"})
    doc.table(["x", "a", "b"], [["r1", 0.1, 0.9], ["r2", 0.5, 0.2]], best_rows={0: "max", 1: "min"})
    doc.table(["x", "SSIM", "PCC"], [["r1", 0.1, 0.2]], groups=[("", 1), ("Nucleus", 2)])
    col, row, grouped = doc.parts[-3:]
    assert r"\textbf{0.500}" in col and r"\textbf{0.100}" not in col
    assert r"\textbf{0.900}" in row and r"\textbf{0.200}" in row and r"\textbf{0.500}" not in row
    assert r"\multicolumn{2}{c}{\textbf{Nucleus}}" in grouped and r"\cmidrule(lr){2-3}" in grouped


def test_text_is_escaped():
    assert latex.tex("a_b 50% #1 & {x}") == r"a\_b 50\% \#1 \& \{x\}"


# ----------------------------------------------------------------------------------------------------- reports

def read_tex(out):
    tex = (out / "report.tex").read_text()
    assert tex.startswith(r"\documentclass") and tex.rstrip().endswith(r"\end{document}")
    assert tex.count(r"\begin{table}") == tex.count(r"\end{table}")
    return tex


def test_run_report(tmp_path):
    run = write_run(tmp_path / "runs", 0)
    report.main([str(run), "--no-pdf"])
    out = run / "report"
    tex = read_tex(out)
    for section in ("Findings", "Settings", "Data split", "Training", "Scores", "Breakdowns", "Image panels", "Log"):
        assert r"\section{" + section + "}" in tex
    assert (out / "figures" / "training.pdf").exists()
    assert list((out / "figures" / "panels").glob("*.png"))


def test_run_report_of_a_run_still_training(tmp_path):
    run = write_run(tmp_path / "runs", 1, finished=False)
    report.main([str(run), "--no-pdf"])
    tex = read_tex(run / "report")
    assert "training: epoch 6" in tex and "No evaluation yet." in tex and r"\section{Breakdowns}" not in tex


def test_cv_report(tmp_path):
    cv = write_cv(tmp_path / "runs", "cv_a", folds=(0, 1, 2), unfinished=(2,))
    report.main([str(cv), "--no-pdf"])
    tex = read_tex(cv / "report")
    assert "2 of 3 runs finished" in tex
    assert r"\section{Folds}" in tex and "folds.json" in tex
    assert "fold 0" in tex and "fold 1" in tex and "mean" in tex


def test_comparison_ranks_the_scored_folders_on_their_common_folds(tmp_path):
    runs = tmp_path / "runs"
    a = write_cv(runs, "cv_ref", folds=(0, 1), quality=0.55)
    b = write_cv(runs, "cv_loss", folds=(0, 1, 2), quality=0.65, loss_ssim=1.0)
    c = write_cv(runs, "cv_new", folds=(0,), unfinished=(0,))                    # nothing scored yet
    report.main([str(a), str(b), str(c), "--no-pdf", "--name", "screen"])
    out = runs / "reports" / "screen"
    tex = read_tex(out)
    assert "No test scores yet: new" in tex
    assert "common folds 0, 1" in tex
    # loss wins the 8 SSIM and PCC columns; MAE, E_dist and C_dist are the same in both (ties: position 1 each)
    assert "Mean Position over 14 common leaderboard columns (folds 0, 1): loss 1.00, ref 1.57" in tex
    assert "model.loss\\_ssim" in tex                                              # the settings that differ
    assert r"\section{Per fold}" in tex and "Test, fold 2." in tex


@pytest.mark.skipif(latex.find_tectonic() is None, reason="Tectonic is not installed")
def test_the_pdf_compiles(tmp_path):
    cv = write_cv(tmp_path / "runs", "cv_a", folds=(0, 1))
    report.main([str(cv)])
    assert (cv / "report" / "report.pdf").exists()
