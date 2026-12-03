import json

import torch

from model import Diffusion, UNet


def clipping_counts(model, schedule, noise, step):
    above = below = 0
    for x in noise.split(4):
        t = torch.full((len(x),), step)
        predicted_noise = model(x, t)
        clean = (x - schedule.noise[step] * predicted_noise) / schedule.signal[step]
        above += (clean > 1).sum().item()
        below += (clean < -1).sum().item()
    return above, below


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    schedule = Diffusion(1000)
    results = []
    for epoch in (100, 650):
        saved = torch.load(f"runs/r2/epoch_{epoch:04d}.pt", map_location="cpu", weights_only=True)
        model = UNet(saved["config"]["width"], large=True).eval()
        model.load_state_dict(saved["model"])

        for seed in (286, 287, 288):
            rng = torch.Generator().manual_seed(seed)
            noise = torch.randn(32, 3, 64, 64, generator=rng)
            for step in (999, 980):
                above, below = clipping_counts(model, schedule, noise, step)
                results.append({
                    "epoch": epoch, "seed": seed, "step": step, "images": len(noise),
                    "signal": schedule.signal[step].item(), "channels": noise.numel(),
                    "above_one": above, "below_minus_one": below,
                })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
