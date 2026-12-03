import argparse
import csv
import json
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from data import TissueImages
from model import Diffusion, UNet


def plot_loss(history, output):
    epochs, train, val = zip(*history)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(epochs, train, label="Train")
    ax.plot(epochs, val, label="Validation (EMA)")
    ax.set(xlabel="Epoch", ylabel="Noise prediction MSE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--output", default="runs/ddpm")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--size", type=int, choices=[64, 128], default=64)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--width", type=int, choices=[32, 48, 64], default=48)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.995)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=285)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "loss.csv").exists() and not args.resume:
        parser.error("This run already has a loss.csv. Choose a new --output directory.")
    train = DataLoader(TissueImages(args.data, "train", args.size, args.augment), batch_size=args.batch_size,
                       num_workers=args.workers, shuffle=True)
    val = DataLoader(TissueImages(args.data, "val", args.size), batch_size=args.batch_size,
                     num_workers=args.workers)
    model = UNet(args.width, args.large).to(args.device)
    diffusion = Diffusion(args.steps).to(args.device)
    decay = args.ema_decay
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    config = dict(vars(args))
    config.pop("resume")
    history = []
    best = float("inf")
    start = 1
    resume_file = output / "resume.pt"

    def save_resume(epoch):
        state = dict(epoch=epoch, model=model.state_dict(), ema=ema.state_dict(),
                     optimizer=optimizer.state_dict(), config=config, history=history,
                     rng=torch.get_rng_state())
        if model.input.weight.is_cuda:
            state["cuda_rng"] = torch.cuda.get_rng_state()
        temp = resume_file.with_suffix(".tmp")
        torch.save(state, temp)
        temp.replace(resume_file)

    if args.resume:
        state = torch.load(resume_file, map_location="cpu", weights_only=True)
        if any(config[k] != v for k, v in state["config"].items() if k not in {"data", "output"}):
            parser.error("Resume with the original training settings")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        if "cuda_rng" in state:
            torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        start = state["epoch"] + 1
        del state
    elif args.save_every:
        save_resume(0)
    (output / "config.json").write_text(json.dumps(config, indent=2))
    with (output / "loss.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_mse", "val_ema_mse", "seconds"])
        writer.writerows(history)
        for epoch in range(start, args.epochs + 1):
            tick = perf_counter()
            model.train()
            total = 0.0
            for images in train:
                optimizer.zero_grad(set_to_none=True)
                loss = diffusion.loss(model, images.to(args.device))
                loss.backward()
                optimizer.step()
                ema.update_parameters(model)
                total += loss.item() * len(images)
            ema.eval()
            val_noise = torch.Generator(device=args.device).manual_seed(args.seed + 1)
            with torch.no_grad():
                val_total = sum(diffusion.loss(ema, images.to(args.device), val_noise).item() * len(images)
                                for images in val)
            train_mse = total / len(train.dataset)
            val_mse = val_total / len(val.dataset)
            row = (epoch, train_mse, val_mse, round(perf_counter() - tick, 2))
            history.append(row)
            writer.writerow(row)
            f.flush()
            print(f"{epoch:3d}  train {train_mse:.5f}  val {val_mse:.5f}  {row[-1]:.1f}s", flush=True)
            weights = dict(model=ema.module.state_dict(), config=config, epoch=epoch)
            if args.save_every:
                if epoch % args.save_every == 0 or epoch == args.epochs:
                    checkpoint = output / f"epoch_{epoch:04d}.pt"
                    temp = checkpoint.with_suffix(".tmp")
                    torch.save(weights, temp)
                    temp.replace(checkpoint)
                if epoch % 25 == 0 or epoch % args.save_every == 0 or epoch == args.epochs:
                    save_resume(epoch)
            elif val_mse < best:
                best = val_mse
                torch.save(weights, output / "best.pt")
            if epoch % 10 == 0 or epoch == args.epochs:
                plot_loss([row[:3] for row in history], output / "loss.png")


if __name__ == "__main__":
    main()
