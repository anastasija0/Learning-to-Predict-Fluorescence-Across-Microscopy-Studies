"""The train / val / test split: whole groups, strata, ratios, randomness, reuse."""
import argparse
import json
from collections import Counter

import pytest

from preprocessing import split as S
from preprocessing.pairs import Pair
from training import config as config_mod

# 24 studies: 3 modalities x 8 studies, of different sizes; each study 2-3 fields of view of 4 slices
STUDIES = {s: ("BF", "PC", "DIC")[s % 3] for s in range(1, 25)}


def fake_pairs(group="study"):
    pairs = []
    for s, mod in STUDIES.items():
        for x in range(2 + s % 2):
            for z in range(4 + (s % 5) * 2):
                g = s if group == "study" else f"{s}/{x}" if group == "fov" else f"{s}/{x}/{z}"
                pairs.append(Pair(study=s, set_no=100 * s + x, modality=mod, z=z, input="i", target="t",
                                  source="S-BIAD1047", group=g, stratum=(mod,)))
    return pairs


def cfg_with(**over):
    args = argparse.Namespace(**{f.name: None for f in config_mod.fields(config_mod.Config)}, config=None)
    cfg = config_mod.from_args(args)
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def sides(split):
    return {s: {p.study for p in split[s]} for s in S.SETS}


def test_groups_stay_whole_and_strata_are_spread():
    cfg = cfg_with(split_ratios=[0.5, 0.25, 0.25], split_stratify_by=["modality"], split_balance="groups",
                   split_shuffle=True)
    split, rep = S.make_split(cfg, fake_pairs(), lambda *_: None)
    by = sides(split)
    assert not (by["train"] & by["val"] or by["train"] & by["test"] or by["val"] & by["test"])
    for mod in ("BF", "PC", "DIC"):                      # each modality: 8 studies -> 4 / 2 / 2
        count = Counter(next(s for s in S.SETS if st in by[s]) for st, m in STUDIES.items() if m == mod)
        assert count == {"train": 4, "val": 2, "test": 2}
    assert rep["strata"]["BF"]["val"]["groups"] == 2 and len(rep["groups"]) == 24


def test_ratios_counted_in_images():
    cfg = cfg_with(split_ratios=[0.7, 0.15, 0.15], split_group_by="fov", split_balance="images", split_shuffle=True)
    pairs = fake_pairs("fov")
    split, rep = S.make_split(cfg, pairs, lambda *_: None)
    for s, want in cfg.ratios.items():
        assert abs(len(split[s]) / len(pairs) - want) < 0.03
    assert any(st["split"] == "mixed" for st in rep["studies"])   # fov groups: a study can be in several sets


def test_a_group_must_keep_its_field_of_view_together():
    with pytest.raises(SystemExit, match="field of view"):
        S.make_split(cfg_with(split_group_by="input_file_id"), fake_pairs("slice"), lambda *_: None)


def test_shuffle_is_seeded():
    pairs = fake_pairs()

    def run(seed):
        cfg = cfg_with(split_ratios=[0.6, 0.2, 0.2], split_balance="groups", split_shuffle=True, split_seed=seed)
        return sides(S.make_split(cfg, pairs, lambda *_: None)[0])

    assert run(1) == run(1)
    assert len({json.dumps({k: sorted(v) for k, v in run(s).items()}) for s in range(8)}) > 1


def test_without_split_settings_the_old_split():
    """No split section: [1 - val_frac, val_frac, 0] by study, largest first, as before."""
    pairs = fake_pairs()
    split, _ = S.make_split(cfg_with(val_frac=0.2), pairs, lambda *_: None)
    sizes = Counter(p.study for p in pairs)
    want = {"train": 0.8 * len(pairs), "val": 0.2 * len(pairs)}
    have, old = {"train": 0, "val": 0}, {}
    for study, n in sorted(sizes.items(), key=lambda kv: (-kv[1], kv[0])):   # the algorithm of earlier versions
        side = max(("train", "val"), key=lambda s: (want[s] - have[s], s == "train"))
        old[study] = side
        have[side] += n
    assert sides(split) == {"train": {s for s, v in old.items() if v == "train"},
                            "val": {s for s, v in old.items() if v == "val"}, "test": set()}


def test_small_strata_are_pooled():
    pairs = fake_pairs()
    pairs = [p for p in pairs if p.modality != "DIC" or p.study == 2]     # DIC: one study only
    log = []
    cfg = cfg_with(split_ratios=[0.5, 0.25, 0.25], split_stratify_by=["modality"], split_balance="groups")
    _, rep = S.make_split(cfg, pairs, log.append)
    assert "(small strata)" in rep["strata"] and any("pooled" in line for line in log)


def test_reuse_a_split_file(tmp_path):
    pairs = fake_pairs()
    cfg = cfg_with(split_ratios=[0.6, 0.2, 0.2], split_stratify_by=["modality"], split_shuffle=True, split_seed=7)
    split, rep = S.make_split(cfg, pairs, lambda *_: None)
    f = tmp_path / "split.json"
    f.write_text(json.dumps(rep))
    again, _ = S.make_split(cfg_with(split_file=str(f)), pairs, lambda *_: None)
    assert sides(again) == sides(split)
    old = {"studies": [{"study": s, "split": "val" if s in (3, 4) else "train"} for s in STUDIES]}   # older format
    f.write_text(json.dumps(old))
    by = sides(S.make_split(cfg_with(split_file=str(f)), pairs, lambda *_: None)[0])
    assert by["val"] == {3, 4} and not by["test"]


def test_studies_by_hand():
    by = sides(S.make_split(cfg_with(val_studies=[1, 2], test_studies=[3]), fake_pairs(), lambda *_: None)[0])
    assert by["val"] == {1, 2} and by["test"] == {3} and len(by["train"]) == 21


def test_too_few_groups():
    pairs = [p for p in fake_pairs() if p.study in (1, 2)]
    with pytest.raises(SystemExit, match="empty"):
        S.make_split(cfg_with(split_ratios=[0.6, 0.2, 0.2]), pairs, lambda *_: None)


def test_pinned_groups_and_sqrt_balance():
    pairs = fake_pairs()
    cfg = cfg_with(split_ratios=[0.5, 0.25, 0.25], split_pin={"train": [3, 6], "test": [9]}, split_balance="sqrt_images",
                   split_stratify_by=["modality"], split_shuffle=True)
    split, rep = S.make_split(cfg, pairs, lambda *_: None)
    by = sides(split)
    assert {3, 6} <= by["train"] and 9 in by["test"] and rep["pin"] == {"train": [3, 6], "test": [9]}
    assert sum(v["groups"] for st in rep["strata"].values() for v in st.values()) == 24 - 3
    log = []
    S.make_split(cfg_with(split_ratios=[0.5, 0.25, 0.25], split_pin={"train": [99]}), pairs, log.append)
    assert any("[99] not in the data, ignored" in line for line in log)
    with pytest.raises(SystemExit, match="pinned to train and val"):
        S.make_split(cfg_with(split_ratios=[0.5, 0.25, 0.25], split_pin={"train": [3], "val": [3]}), pairs,
                     lambda *_: None)


# ---------------------------------------------------------------------------- K-fold cross-validation
def fold_cfg(k, **over):
    return cfg_with(split_ratios=[0.7, 0.15, 0.15], split_stratify_by=["modality"], split_balance="groups",
                    split_shuffle=True, split_folds=5, split_fold=k, **over)


def test_folds_partition_train_and_val_and_keep_the_test_set():
    pairs = fake_pairs()
    holdout = sides(S.make_split(cfg_with(split_ratios=[0.7, 0.15, 0.15], split_stratify_by=["modality"],
                                          split_balance="groups", split_shuffle=True), pairs, lambda *_: None)[0])
    folds = [S.make_split(fold_cfg(k), pairs, lambda *_: None) for k in range(5)]
    vals = [sides(split)["val"] for split, _ in folds]
    for split, rep in folds:
        by = sides(split)
        assert by["test"] == holdout["test"]                            # the same test set as without folds
        assert by["train"] | by["val"] == holdout["train"] | holdout["val"] and not by["train"] & by["val"]
        assert rep["folds"] == 5 and all(g["fold"] is not None for g in rep["groups"] if g["split"] != "test")
    assert all(vals) and sum(len(v) for v in vals) == len(set().union(*vals))   # each group validates once
    assert set().union(*vals) == holdout["train"] | holdout["val"]
    again = sides(S.make_split(fold_cfg(2), pairs, lambda *_: None)[0])
    assert again["val"] == vals[2]                                      # seeded: every run gets the same folds
    for v in vals:                                                      # stratified: each modality in each fold
        assert {STUDIES[s] for s in v} == {"BF", "PC", "DIC"}


def test_pinned_groups_always_train():
    pairs = fake_pairs()
    for k in range(5):
        by = sides(S.make_split(fold_cfg(k, split_pin={"train": [1, 2]}), pairs, lambda *_: None)[0])
        assert {1, 2} <= by["train"]


def test_too_few_groups_for_the_folds():
    pairs = [p for p in fake_pairs() if p.study <= 5]                  # 1 test, 4 left: not enough for 5 folds
    with pytest.raises(SystemExit, match="could not make 5 folds"):
        S.make_split(cfg_with(split_ratios=[0.6, 0.2, 0.2], split_balance="groups", split_folds=5), pairs,
                     lambda *_: None)
    with pytest.raises(SystemExit, match="pin val"):
        cfg = fold_cfg(0)
        cfg.split_pin = {"val": [3]}
        config_mod._check(cfg)
