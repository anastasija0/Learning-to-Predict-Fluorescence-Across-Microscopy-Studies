"""Scoring the model: metrics, whole-image prediction, validation during training and the final evaluation.

    metrics.py    SSIM, PCC, MAE, MSE, PSNR, Euclidean distance; summaries per study / modality
    stitching.py  whole-image prediction from overlapping tiles blended with a Hann window
    evaluate.py   validation on fixed patches every epoch; whole-image evaluation against the input baseline
    figures.py    sample grids and per-image comparison panels

Re-evaluate a trained run:  python -m training.train --eval-only runs/<run> --checkpoint latest
"""
