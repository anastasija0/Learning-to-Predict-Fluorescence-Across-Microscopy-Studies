"""Training pix2pix on Light My Cells: transmitted light (BF / PC / DIC) -> fluorescence.

    config.py  all settings of a run (defaults -> YAML -> command-line flags)
    run.py     the run folder: log, run info, metrics.csv and curves, atomic checkpoint writes
    train.py   the command that runs it all: training, validation every epoch, checkpoints, final evaluation

The data side is in preprocessing/, the networks in model/, metrics and evaluation in validation/.
"""
