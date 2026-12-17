"""Exploratory data analysis of a dataset without looking at the images: python -m eda.report (see report.py).

    collect.py    the per-image table: what the catalog knows of every image, plus what the images on this
                  machine add (pixel statistics the catalog lacks, the foreground of the training targets)
    summarize.py  the summary (per dataset, modality, organelle, study), the consistency checks, the flags
    report.py     the command: writes summary.json, studies.csv, images.csv, flags.csv
"""
