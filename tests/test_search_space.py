"""`opt` markers in config files (training/search_space.py): what they search, and what refuses them."""
import argparse

import pytest
import yaml

from training import config as C
from training import search_space as S


def args_for(config=None, **flags):
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=str(config) if config else None)
    for k, v in flags.items():
        setattr(ns, k, v)
    return ns


def test_markers():
    assert S.parse("lr", 0.0002) is None and S.parse("run_name", "optimal") is None    # values, not markers
    assert S.parse("lr", "opt") == S.DEFAULTS["lr"]
    assert S.parse("lr", "opt(1e-5, 1e-3, log)") == S.Dist("float", 1e-5, 1e-3, True)
    assert S.parse("epochs", "opt(10, 60, step=10)") == S.Dist("int", 10, 60, False, 10)
    assert S.parse("lambda_l1", " opt( 10 , 200.0 ) ") == S.Dist("float", 10, 200.0)
    assert S.parse("ngf", "opt[32, 48, 64]") == S.Dist("categorical", choices=(32, 48, 64))
    assert S.parse("norm", "opt") == S.Dist("categorical", choices=("batch", "instance"))      # a Literal
    assert S.parse("amp", "opt") == S.Dist("categorical", choices=(False, True))               # a bool
    assert S.parse("meta_features", "opt[pixel_size, modality]") == S.Dist("subset", choices=("pixel_size", "modality"))
    assert S.parse("meta_features", "opt").kind == "subset"


@pytest.mark.parametrize("name, value, match", [
    ("split_ratios", "opt", "same data"),
    ("seed", "opt", "same data"),
    ("best_metric", "opt", "objective"),
    ("eval_stride", "opt", "eval-only"),
    ("db_path", "opt", "bookkeeping"),
    ("samples_per_epoch", "opt", "no built-in range"),
    ("lr", "opt(1e-3, 1e-5)", "low < high"),
    ("lr", "opt(0, 1e-3, log)", "low > 0"),
    ("ngf", "opt(16.0, 64)", "integer"),
    ("lr", "opt(1e-5)", "low, high"),
    ("lr", "opt(1e-5, 1e-3, cubic)", "understands"),
    ("ngf", "opt[32, 32]", "twice"),
    ("meta_features", "opt(1, 2)", "is a list"),
    ("nope", "opt", "unknown setting"),
])
def test_mistakes_are_named(name, value, match):
    with pytest.raises(SystemExit, match=match):
        S.parse(name, value)


def test_trials_suggest_and_round_trip():
    optuna = pytest.importorskip("optuna")
    space = {"lr": S.parse("lr", "opt"), "ngf": S.parse("ngf", "opt[8, 16]"), "epochs": S.parse("epochs", "opt(1, 3)"),
             "meta_features": S.parse("meta_features", "opt[pixel_size, modality]")}
    study = optuna.create_study()
    trial = study.ask()
    values = S.suggest(trial, space)
    assert 2e-5 <= values["lr"] <= 1e-3 and values["ngf"] in (8, 16) and values["epochs"] in (1, 2, 3)
    assert set(values["meta_features"]) <= {"pixel_size", "modality"}
    study.tell(trial, 1.0)
    assert S.values_of(study.trials[0].params, space) == values
    assert S.load(S.dump(space)) == space
    cfg = C.Config().replace(organelles=["Nucleus"])
    S.check(space, cfg)
    with pytest.raises(SystemExit, match="isn't a valid value"):
        S.check({"ngf": S.Dist("categorical", choices=(0, 8))}, cfg)


@pytest.fixture
def experiment(tmp_path):
    exp = tmp_path / "exp"
    exp.mkdir()
    for part in C.SECTION_FILES:
        (exp / f"{part}.yaml").write_text("{}\n")
    (exp / "training.yaml").write_text("lr: opt\nepochs: opt(1, 4)\n")
    (exp / "model.yaml").write_text("ngf: opt[8, 16]\nnorm: opt\n")
    (exp / "nucleus.yaml").write_text(yaml.safe_dump({"run": {"run_name": "n"}, "data": {"organelles": ["Nucleus"]},
                                                      "model": {"norm": "instance"}}))   # fixes one again
    return exp


def test_a_config_with_opt_is_for_the_search_only(experiment):
    with pytest.raises(SystemExit, match="training.hpo"):
        C.from_args(args_for(experiment / "nucleus.yaml"))                 # training.train / cv refuse it
    space = {}
    cfg = C.from_args(args_for(experiment / "nucleus.yaml"), search=space)
    assert set(space) == {"lr", "epochs", "ngf"} and cfg.norm == "instance"   # the organelle file fixed norm
    assert (cfg.lr, cfg.epochs, cfg.ngf) == (C.Config().lr, C.Config().epochs, C.Config().ngf)   # their defaults
    space = {}
    C.from_args(args_for(experiment / "nucleus.yaml", lr=1e-4), search=space)
    assert "lr" not in space                                                 # a flag fixes it too


def test_the_example_search_config_loads():
    space = {}
    cfg = C.from_args(args_for(C.ROOT / "configs" / "pix2pix_equivariant" / "hpo_nucleus.yaml"), search=space)
    assert cfg.organelles == ["Nucleus"] and space and "lr" in space
    S.check(space, cfg)
