import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch
from ignite.metrics import FID, InceptionScore
from torch.utils.data import DataLoader, Subset

from data import TissueImages
from evaluate import evaluate, inception_input
from summarize_grids import summarize


@torch.inference_mode()
def real_reference(data, device):
    val = TissueImages(data, "val")
    test = TissueImages(data, "test")
    indices = torch.randperm(len(test), generator=torch.Generator().manual_seed(286))[:len(val)]
    fid = FID(device=device)
    score = InceptionScore(device=device)
    for a, b in zip(DataLoader(val, batch_size=32), DataLoader(Subset(test, indices.tolist()), batch_size=32)):
        real = inception_input(b)
        fid.update((inception_input(a), real))
        score.update(real)
    return dict(images=len(val), fid_ignite_prob1000=fid.compute(), inception_score=score.compute())


def compare_grids(args):
    output = args.runs / "grid_validation"
    for epoch in (100, 650):
        checkpoint = args.runs / "r2" / f"epoch_{epoch:04d}.pt"
        for grid in ("endpoints", "leading"):
            for seed in (286, 287, 288):
                folder = output / f"e{epoch}_{grid}_{seed}"
                metrics = folder / "metrics.json"
                if not metrics.exists():
                    evaluate(checkpoint, args.data, "val", folder, 32, args.device, seed, 50, grid)
    best = min(summarize(output), key=lambda row: row["fid"])
    selected = dict(epoch=best["epoch"], grid=best["grid"], mean_validation_fid=best["fid"], test_seed=289)
    (output / "selected.json").write_text(json.dumps(selected, indent=2))
    metrics = output / "test/metrics.json"
    if metrics.exists():
        previous = json.loads(metrics.read_text())
        if (previous["epoch"], previous["grid"], previous["seed"]) == (selected["epoch"], selected["grid"], 289):
            return
    checkpoint = args.runs / "r2" / f"epoch_{selected['epoch']:04d}.pt"
    evaluate(checkpoint, args.data, "test", output / "test", 32, args.device, 289, 50, selected["grid"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["r1", "r2", "all", "finish", "grids"])
    p.add_argument("--data", default="data")
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", type=Path, default=Path("runs"))
    args = p.parse_args()
    if args.stage == "grids":
        compare_grids(args)
        return
    epochs = 650
    cadence = 100
    candidates = list(range(cadence, epochs, cadence)) + [epochs]
    output = args.runs / "comparison"
    output.mkdir(parents=True, exist_ok=True)

    def score(name, checkpoint):
        folder = output / name / checkpoint.stem
        metrics = folder / "metrics.json"
        if metrics.exists():
            return json.loads(metrics.read_text())
        return evaluate(checkpoint, args.data, "val", folder, 32, args.device, 286, 50, grid="endpoints")

    baseline = args.runs / "ddpm" / "best.pt"
    score("r0", baseline)
    for name in ("r1", "r2"):
        if args.stage not in (name, "all"):
            continue
        run = args.runs / name
        last = run / f"epoch_{epochs:04d}.pt"
        if not last.exists():
            cmd = [sys.executable, "-u", "train.py", "--data", args.data, "--device", args.device,
                   "--output", str(run), "--epochs", str(epochs), "--augment", "--ema-decay", "0.9995",
                   "--save-every", str(cadence)]
            if name == "r2":
                cmd += ["--large", "--width", "64", "--steps", "1000"]
            if (run / "resume.pt").exists():
                cmd.append("--resume")
            subprocess.run(cmd, check=True)
        for epoch in candidates:
            score(name, run / f"epoch_{epoch:04d}.pt")

    if args.stage not in ("all", "finish"):
        return
    checkpoints = [("r0", baseline)] + [(name, args.runs / name / f"epoch_{epoch:04d}.pt")
                                        for name in ("r1", "r2") for epoch in candidates]
    rows = []
    for name, checkpoint in checkpoints:
        metrics = score(name, checkpoint)
        rows.append(dict(run=name, checkpoint=str(checkpoint), **metrics))
    winner = min(rows, key=lambda row: row["fid_ignite_prob1000"])
    with (output / "validation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    (output / "selected.json").write_text(json.dumps(winner, indent=2))
    if not (output / "test/metrics.json").exists():
        evaluate(Path(winner["checkpoint"]), args.data, "test", output / "test", 32, args.device, 286, 50, grid="endpoints")
    if not (output / "reference.json").exists():
        device = "cpu" if args.device == "mps" else args.device
        (output / "reference.json").write_text(json.dumps(real_reference(args.data, device), indent=2))


if __name__ == "__main__":
    main()
