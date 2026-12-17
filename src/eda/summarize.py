"""The EDA summary of a per-image table (collect.py): what summary.json, studies.csv and flags.csv hold.

Counting conventions:
  - an input image is one transmitted-light z-slice; a field of view (FOV) is one image_X of a study;
  - organelle shares are shares of FOVs that have that target (a FOV can have several; none has all four);
  - target intensities and foreground are those of the training targets (one per FOV and organelle: LMC1's image,
    or the best-focus slice of an LMC2 target stack), input intensities are over every input slice;
  - a summary of numbers is {n, min, p5, median, p95, max} over the images that have the number.

Flags (flags.csv, one row per image and reason; the thresholds are the constants below):
  blank          the image is constant (px_std = 0)
  dark           P99.8 - P1 < DARK counts: hardly any signal (the preprocessing rule 'blank images and dark frames')
  saturated      more than SATURATED of the pixels at the type's maximum
  mostly_zero    more than MOSTLY_ZERO of the pixels are 0
  low_contrast   training target with (P99.8 - P2) / P50 < LOW_CONTRAST: almost empty; percentile normalisation
                 stretches its noise (the official 2 / 99.8 normalisation is unclipped: huge values)
  bright_tail    training target whose maximum is more than BRIGHT_TAIL times its P2-P99.8 range above P2 (hot
                 pixels, debris; clipped to 1 in training)
  no_foreground  training target without a single tile training would keep (fg_thresh / min_fg)
  unreadable     reading the image failed
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DARK = 25.0
SATURATED = 0.01
MOSTLY_ZERO = 0.5
LOW_CONTRAST = 0.5
BRIGHT_TAIL = 5.0
EXAMPLES = 10                                             # examples listed per consistency check


# ============================================================================ helpers
def _plain(value):
    """A JSON-friendly scalar (numpy -> Python, NaN -> None, floats rounded)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 6)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def dist(values):
    """{n, min, p5, median, p95, max} of the non-missing values (n = 0 and nothing else if there are none)."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if not v.size:
        return {"n": 0}
    q = np.percentile(v, [0, 5, 50, 95, 100])
    return {"n": int(v.size), **{k: _plain(x) for k, x in zip(("min", "p5", "median", "p95", "max"), q)}}


def counts(values, limit=20):
    """{value: count} of the non-missing values, most frequent first (at most `limit`)."""
    s = pd.Series(values).dropna()
    s = s[s.astype(str).str.len() > 0]
    return {str(k): int(n) for k, n in s.value_counts().head(limit).items()}


def share(part, whole):
    return round(part / whole, 4) if whole else None


def derived(df):
    """Columns computed from the statistics: dynamic range, contrast, bright tail."""
    df = df.copy()
    rng = df["p99_8"] - df["p2"]
    df["range"] = rng
    df["contrast"] = rng / df["p50"].where(df["p50"] > 0)
    df["tail"] = (df["px_max"] - df["p2"]) / rng.where(rng > 0)
    df["kept_share"] = pd.to_numeric(df["tiles_kept"], errors="coerce") / \
        pd.to_numeric(df["tiles"], errors="coerce").where(lambda t: t > 0)
    return df


def fov_table(df):
    """One row per field of view: study, its input modality(ies), its organelles, its input slices."""
    inputs = df[df["role"] == "input"]
    targets = df[df["role"] == "target"]
    by = ["study", "fov"]
    out = pd.DataFrame(df[by].drop_duplicates())
    out = out.merge(inputs.groupby(by)["modality"].agg(lambda m: "+".join(sorted(set(m.dropna())))).rename(
        "modality").reset_index(), on=by, how="left")
    out = out.merge(inputs.groupby(by).size().rename("n_inputs").reset_index(), on=by, how="left")
    out = out.merge(targets.groupby(by)["organelle"].agg(lambda o: "+".join(sorted(set(o.dropna())))).rename(
        "organelles").reset_index(), on=by, how="left")
    out["n_inputs"] = out["n_inputs"].fillna(0).astype(int)
    out["organelles"] = out["organelles"].fillna("")
    out["modality"] = out["modality"].fillna("")
    return out


# ============================================================================ sections
def intensity(rows, target=False):
    """Intensity summary of a group of images (the ones with statistics)."""
    s = rows[rows["p2"].notna()]
    out = {"images": int(len(rows)), "with_stats": int(len(s)), "dtype": counts(s["dtype"]),
           "p2": dist(s["p2"]), "p50": dist(s["p50"]), "p99_8": dist(s["p99_8"]), "max": dist(s["px_max"]),
           "range_p2_p99_8": dist(s["range"]), "contrast": dist(s["contrast"]),
           "frac_zero": dist(s["frac_zero"]), "frac_saturated": dist(s["frac_saturated"]),
           "sharpness": dist(s["norm_variance"]),
           "blank": int((s["px_std"] == 0).sum()), "dark": int(((s["p99_8"] - s["p1"]) < DARK).sum()),
           "saturated": int((s["frac_saturated"] > SATURATED).sum())}
    if target:
        out["bright_tail"] = dist(s["tail"])
        out["low_contrast"] = int((s["contrast"] < LOW_CONTRAST).sum())
    return out


def foreground_summary(rows):
    """Foreground of a group of training targets (the ones whose foreground was measured)."""
    f = rows[pd.to_numeric(rows["tiles"], errors="coerce").notna()]
    if f.empty:
        return {"measured": 0}
    tiles = pd.to_numeric(f["tiles"]).sum()
    kept = pd.to_numeric(f["tiles_kept"]).sum()
    return {"measured": int(len(f)), "frac_above_fg": dist(f["frac_above_fg"]),
            "otsu": dist(f["otsu"]), "frac_above_otsu": dist(f["frac_above_otsu"]),
            "tiles": int(tiles), "tiles_kept": int(kept), "kept_share": share(kept, tiles),
            "kept_share_per_image": dist(f["kept_share"]),
            "no_foreground": int((pd.to_numeric(f["tiles_kept"]) == 0).sum())}


def stacks(df):
    """One row per z-stack (study, fov, channel): its slices, the focus table's best z and slice count, and the
    sharpest slice by the statistics (where every slice has them)."""
    z = df[df["z"].notna()]
    rows = []
    for (study, fov, channel), g in z.groupby(["study", "fov", "channel"]):
        zs = sorted(int(v) for v in g["z"])
        sharp = g["norm_variance"]
        rows.append({"study": study, "fov": fov, "channel": channel, "role": g["role"].iloc[0],
                     "n": len(zs), "z": zs, "focus_z": _plain(g["focus_z"].iloc[0]),
                     "n_z": _plain(g["focus_n_z"].iloc[0]),
                     "sharpest_z": int(g.loc[sharp.idxmax(), "z"]) if sharp.notna().all() and len(g) > 1 else None})
    return pd.DataFrame(rows, columns=["study", "fov", "channel", "role", "n", "z", "focus_z", "n_z", "sharpest_z"])


def focus_summary(st):
    """Per channel: how many stacks have a best focus in the focus table, where it is, and whether the sharpest
    slice by the statistics agrees with it."""
    out = {}
    for channel, g in st.groupby("channel"):
        known = g[g["focus_z"].notna()]
        both = known[known["sharpest_z"].notna()]
        diff = (both["sharpest_z"] - both["focus_z"]).abs()
        out[channel] = {"stacks": int(len(g)), "focus_known": int(len(known)), "slices": dist(g["n"]),
                        "focus_z": dist(known["focus_z"]),
                        "focus_z_relative": dist(known["focus_z"] / (known["n"] - 1).where(known["n"] > 1)),
                        "sharpest_vs_focus": {"compared": int(len(both)), "same": int((diff == 0).sum()),
                                              "within_1": int((diff <= 1).sum())}}
    return out


def consistency(df, fovs, st, file_counts):
    """Checks that need no image: {check: {count, examples}}."""
    def check(items):
        items = list(items)
        return {"count": len(items), "examples": items[:EXAMPLES]}

    name = lambda s, f: f"Study_{int(s)}/image_{int(f)}"     # noqa: E731
    out = {
        "fovs_without_target": check(name(r.study, r.fov) for r in fovs.itertuples() if not r.organelles),
        "fovs_without_input": check(name(r.study, r.fov) for r in fovs.itertuples() if r.n_inputs == 0),
    }
    gaps = []
    for r in st.itertuples():
        expected = int(r.n_z) if r.n_z is not None and not pd.isna(r.n_z) else max(r.z) + 1
        missing = sorted(set(range(expected)) - set(r.z))
        if missing:
            gaps.append(f"{name(r.study, r.fov)} {r.channel}: missing z {missing[:10]}")
    out["incomplete_stacks"] = check(gaps)
    sized = df[df["width"].notna()]
    sizes = sized.groupby(["study", "fov"])[["width", "height"]].apply(   # columns picked: any pandas version
        lambda g: sorted({f"{int(w)}x{int(h)}" for w, h in zip(g["width"], g["height"])}))
    out["size_mismatch_in_fov"] = check(f"{name(*k)}: {v}" for k, v in sizes.items() if len(v) > 1)
    px = df[df["pixel_size"].notna()].groupby(["study", "fov"])["pixel_size"].agg(lambda p: sorted(set(p.round(5))))
    out["pixel_size_mismatch_in_fov"] = check(f"{name(*k)}: {v}" for k, v in px.items() if len(v) > 1)
    dup = df[df["sha256"].notna() & df["sha256"].duplicated(keep=False)]
    out["duplicate_files"] = check(" = ".join(g["rel_path"]) for _, g in dup.groupby("sha256"))
    out["not_on_this_machine"] = check(df.loc[~df["local"], "rel_path"])
    out["unreadable"] = check(f"{r.rel_path}: {r.read_error}" for r in df[df["read_error"].notna()].itertuples())
    out["download_failed"] = {"count": sum(n for k, n in file_counts.items() if k.endswith("/failed"))}
    out["unrecognised_tiffs"] = {"count": sum(n for k, n in file_counts.items() if k.startswith("image/")),
                                 "note": "TIFFs whose name doesn't follow image_X_<channel>[_z<k>]: not used"}
    return out


def flags(df):
    """One row per (image, reason) of the flags in the module docstring."""
    s = df[df["p2"].notna()]
    t = s[s["training_target"]]
    f = df[df["training_target"] & pd.to_numeric(df["tiles"], errors="coerce").notna()]
    found = [
        ("blank", s[s["px_std"] == 0], "px_std"),
        ("dark", s[(s["p99_8"] - s["p1"]) < DARK], "range"),
        ("saturated", s[s["frac_saturated"] > SATURATED], "frac_saturated"),
        ("mostly_zero", s[s["frac_zero"] > MOSTLY_ZERO], "frac_zero"),
        ("low_contrast", t[t["contrast"] < LOW_CONTRAST], "contrast"),
        ("bright_tail", t[t["tail"] > BRIGHT_TAIL], "tail"),
        ("no_foreground", f[pd.to_numeric(f["tiles_kept"]) == 0], "tiles"),
        ("unreadable", df[df["read_error"].notna()], "read_error"),
    ]
    cols = ["key", "study", "fov", "role", "channel", "z"]
    parts = [g[cols].assign(reason=reason, value=g[col].astype(str)) for reason, g, col in found if len(g)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*cols, "reason", "value"])


def study_summary(study, g, fovs, total_inputs, st):
    """Everything about one study."""
    inputs, targets = g[g["role"] == "input"], g[g["role"] == "target"]
    tt = g[g["training_target"]]
    f = fovs[fovs["study"] == study]
    n_fov = len(f)
    organelles = {}
    for o in sorted(targets["organelle"].dropna().unique()):
        n = int(f["organelles"].str.split("+").apply(lambda xs, o=o: o in xs).sum())
        organelles[o] = {"fovs": n, "share_of_fovs": share(n, n_fov),
                         "labels": counts(tt.loc[tt["organelle"] == o, "label"])}
    modality = inputs["modality"].value_counts()
    return {
        "fovs": n_fov, "input_images": int(len(inputs)), "share_of_dataset_inputs": share(len(inputs), total_inputs),
        "target_images": int(len(targets)), "training_targets": int(len(tt)),
        "modalities": {m: share(int(n), len(inputs)) for m, n in modality.items()},
        "organelles": organelles, "organelle_combinations": counts(f["organelles"].replace("", "none")),
        "input_slices_per_stack": dist(st.loc[(st["study"] == study) & (st["role"] == "input"), "n"]),
        "image_size": counts([f"{int(w)}x{int(h)}" for w, h in zip(g["width"], g["height"])
                              if pd.notna(w) and pd.notna(h)]),
        "pixel_size_um": counts(g["pixel_size"].round(5)), "z_step_um": counts(g["z_step"].round(4)),
        "objective": counts([f"{_plain(m)}x NA {_plain(a)} {i or ''}".strip()
                             for m, a, i in zip(g["objective_mag"], g["objective_na"], g["immersion"])
                             if pd.notna(m)]),
        "microscope": counts(g["microscope"]), "cell_line": counts(g["cell_line"]),
        "intensity": {"input": intensity(inputs),
                      **{o: intensity(tt[tt["organelle"] == o], target=True) for o in organelles}},
        "foreground": {o: foreground_summary(tt[tt["organelle"] == o]) for o in organelles},
        "local_images": int(g["local"].sum()), "with_stats": int(g["p2"].notna().sum()),
    }


def summarize(df, file_counts, dataset, settings):
    """(summary dict, studies DataFrame, flags DataFrame) of a per-image table."""
    df = derived(df)
    fovs = fov_table(df)
    st = stacks(df)
    inputs, targets = df[df["role"] == "input"], df[df["role"] == "target"]
    tt = df[df["training_target"]]
    n_fov = len(fovs)
    summary = {
        "dataset": dataset, "settings": settings,
        "overview": {"studies": int(df["study"].nunique()), "fovs": n_fov, "input_images": int(len(inputs)),
                     "target_images": int(len(targets)), "training_targets": int(len(tt)),
                     "z_stacks": int(len(st)), "size_gb": _plain(df["size_bytes"].sum() / 1e9)},
        "coverage": {role: {"images": int(len(g)), "on_this_machine": int(g["local"].sum()),
                            "stats_from_catalog": int((g["stats_source"] == "catalog").sum()),
                            "stats_computed": int((g["stats_source"] == "computed").sum()),
                            "without_stats": int(g["stats_source"].isna().sum())}
                     for role, g in df.groupby("role")},
    }
    summary["coverage"]["training_targets_foreground_measured"] = int(
        pd.to_numeric(tt["tiles"], errors="coerce").notna().sum())
    summary["by_modality"] = {
        m: {"studies": sorted(int(s) for s in g["study"].unique()), "fovs": int(g.groupby(["study", "fov"]).ngroups),
            "input_images": int(len(g)), "share_of_inputs": share(len(g), len(inputs)),
            "slices_per_stack": dist(st.loc[(st["channel"] == m) & (st["role"] == "input"), "n"])}
        for m, g in inputs.groupby("modality")}
    summary["by_organelle"] = {}
    for o, g in tt.groupby("organelle"):
        fov_n = int(g.groupby(["study", "fov"]).ngroups)
        summary["by_organelle"][o] = {
            "studies": sorted(int(s) for s in g["study"].unique()), "fovs": fov_n, "share_of_fovs": share(fov_n, n_fov),
            "input_images_with_it": int(inputs.merge(g[["study", "fov"]].drop_duplicates()).shape[0]),
            "target_images": int((targets["organelle"] == o).sum()), "labels": counts(g["label"])}
    summary["organelle_combinations"] = counts(fovs["organelles"].replace("", "none"))
    mod_org = {}
    for m, g in fovs.groupby("modality"):
        mod_org[m or "none"] = {o: int(g["organelles"].str.split("+").apply(lambda xs, o=o: o in xs).sum())
                                for o in summary["by_organelle"]}
    summary["fovs_by_modality_and_organelle"] = mod_org
    summary["intensity"] = {"input": {m: intensity(g) for m, g in inputs.groupby("modality")},
                            "target": {o: intensity(g, target=True) for o, g in tt.groupby("organelle")}}
    summary["foreground"] = {o: foreground_summary(g) for o, g in tt.groupby("organelle")}
    summary["focus"] = focus_summary(st)
    summary["consistency"] = consistency(df, fovs, st, file_counts)
    fl = flags(df)
    summary["flags"] = {r: int(n) for r, n in fl["reason"].value_counts().items()}
    summary["studies"] = {}
    for study, g in df.groupby("study"):
        s = study_summary(study, g, fovs, len(inputs), st)
        s["flags"] = {r: int(n) for r, n in fl.loc[fl["study"] == study, "reason"].value_counts().items()}
        summary["studies"][str(int(study))] = s
    return summary, study_table(summary), fl


def study_table(summary):
    """studies.csv: one row per study, the main numbers of summary['studies']."""
    organelles = sorted(summary["by_organelle"])
    rows = []
    for study, s in summary["studies"].items():
        row = {"study": int(study), "fovs": s["fovs"], "input_images": s["input_images"],
               "share_of_dataset_inputs": s["share_of_dataset_inputs"],
               "modality": "+".join(s["modalities"]),
               "slices_per_stack": s["input_slices_per_stack"].get("median"),
               "image_size": ", ".join(s["image_size"]), "pixel_size_um": ", ".join(s["pixel_size_um"]),
               "objective": ", ".join(s["objective"]), "microscope": ", ".join(s["microscope"]),
               "cell_line": ", ".join(s["cell_line"]),
               "input_p99_8_median": s["intensity"]["input"]["p99_8"].get("median")}
        for o in organelles:
            info = s["organelles"].get(o, {})
            row[f"{o}_fovs"] = info.get("fovs", 0)
            row[f"{o}_share_of_fovs"] = info.get("share_of_fovs", 0)
            row[f"{o}_labels"] = ", ".join(info.get("labels", {}))
            row[f"{o}_kept_tile_share"] = s["foreground"].get(o, {}).get("kept_share")
        row["flags"] = sum(s["flags"].values())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("study")
