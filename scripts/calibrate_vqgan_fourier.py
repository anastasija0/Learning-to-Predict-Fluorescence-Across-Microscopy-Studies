"""Measure a Fourier coefficient on training crops and exercise the full GAN update before a large run."""
import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from model import build
from preprocessing import patches, tiles
from preprocessing.split import load_splits
from training.config import from_args
from training.run import seed_all


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = from_args(args)
    seed_all(cfg.seed)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_properties(device)
    print(f"GPU {gpu.name}, {gpu.total_memory / 2**30:.1f} GiB", flush=True)
    model = build(cfg, device, print)
    sizes = {name: sum(p.numel() for p in net.parameters()) for name, net in
             (("generator", model.G), ("discriminator", model.D))}
    print(f"Parameter counts {sizes}, total {sum(sizes.values()):,}", flush=True)
    if sum(sizes.values()) > 50_000_000:
        raise ValueError("VQGAN exceeds 50M parameters")

    train, _, _, _ = load_splits(cfg, required={"train"})
    index = tiles.build_tile_index(train, cfg)
    train = tiles.keep_with_tiles(train, index, cfg)
    loader = patches.make_loader(train, index, cfg)
    ratios = []
    seen = torch.zeros(len(cfg.organelles), dtype=torch.long)
    for step, batch in enumerate(loader, 1):
        x, y, present = batch[:3]
        mask = present.repeat_interleave(x.shape[1], 0)
        seen += mask.long().sum(0)
        inputs, target, _ = model._targets(x.flatten(0, 1), y.flatten(0, 1), mask)
        with torch.no_grad(), model._autocast():
            pred = model.G(inputs)
        pred = pred.detach().float().requires_grad_(True)
        _, parts = model.rec(pred, target, mask)
        base = sum(model.rec.weights[k] * v for k, v in parts.items() if k != "complex_fourier")
        base_norm = torch.autograd.grad(base, pred, retain_graph=True)[0].norm().item()
        fourier_norm = torch.autograd.grad(parts["complex_fourier"], pred)[0].norm().item()
        if base_norm > 0 and fourier_norm > 0 and math.isfinite(base_norm / fourier_norm):
            ratios.append(0.10 * base_norm / fourier_norm)
        if len(ratios) >= 8 and seen.min() > 0:
            break
        if step >= 64:
            raise ValueError(f"Insufficient training signal for calibration after {step} batches: {seen.tolist()}")

    weight = statistics.median(ratios)
    model.rec.weights["complex_fourier"] = weight
    model.epoch = cfg.vq_disc_start
    values = model.train_batch(batch)
    if not all(math.isfinite(float(value)) for value in values.values()):
        raise FloatingPointError(f"Nonfinite GAN preflight: {values}")
    report = dict(parameters=sizes, gpu=gpu.name, training_patches=dict(zip(cfg.organelles, seen.tolist())),
                  output_gradient_target=0.10, coefficient=weight, batch_coefficients=ratios,
                  gan_preflight=values, peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30)
    print(json.dumps(report, indent=2), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(args.output)


if __name__ == "__main__":
    main()
