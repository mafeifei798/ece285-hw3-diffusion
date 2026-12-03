import argparse
import json
from pathlib import Path

import torch
from ignite.metrics import FID, InceptionScore
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from torchvision.utils import save_image

from data import TissueImages
from model import Diffusion, UNet


def inception_input(images):
    pixels = ((images.detach().cpu().clamp(-1, 1) + 1) * 127.5).round().byte()
    resized = [TF.to_pil_image(x).resize((299, 299), Image.Resampling.BILINEAR) for x in pixels]
    return torch.stack([TF.to_tensor(x) for x in resized])


@torch.inference_mode()
def evaluate(checkpoint, data, split, output, batch_size, device, seed, ddim_steps=None, grid="leading"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    model = UNet(config["width"], large=config.get("large", False)).to(device).eval()
    model.load_state_dict(saved["model"])
    diffusion = Diffusion(config["steps"]).to(device)
    dataset = TissueImages(data, split, config["size"])
    batches = DataLoader(dataset, batch_size=batch_size)
    noise = torch.Generator(device=device).manual_seed(seed)
    metric_device = "cpu" if str(device).startswith("mps") else device
    fid = FID(device=metric_device)
    score = InceptionScore(device=metric_device)
    preview = []
    preview_count = 0
    white_count = 0
    for real in batches:
        if ddim_steps is None:
            samples = diffusion.sample(model, len(real), config["size"], noise)
        else:
            samples = diffusion.ddim(model, len(real), config["size"], ddim_steps, noise, grid)
        pixels = ((samples.clamp(-1, 1) + 1) * 127.5).round()
        white_pixels = (pixels >= 240).all(dim=1)
        white_fraction = white_pixels.float().mean(dim=(1, 2))
        white_count += (white_fraction >= 0.95).sum().item()
        if preview_count < 16:
            part = samples[:16 - preview_count].cpu()
            preview.append(part)
            preview_count += len(part)
        fake = inception_input(samples)
        fid.update((fake, inception_input(real)))
        score.update(fake)
    result = dict(split=split, images=len(dataset), epoch=saved["epoch"], seed=seed,
                  near_white=white_count, grid=grid if ddim_steps else None,
                  sampler="ddim" if ddim_steps else "ddpm", sampling_steps=ddim_steps or config["steps"],
                  fid_ignite_prob1000=fid.compute(), inception_score=score.compute())
    output.mkdir(parents=True, exist_ok=True)
    save_image((torch.cat(preview) + 1) / 2, output / "samples.png", nrow=4)
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--data", default="data")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ddim-steps", type=int)
    parser.add_argument("--grid", choices=["endpoints", "leading"], default="leading")
    parser.add_argument("--seed", type=int, default=286)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    folder = args.split if args.ddim_steps is None else f"{args.split}_ddim{args.ddim_steps}_{args.grid}_s{args.seed}"
    evaluate(args.checkpoint, args.data, args.split, args.output or args.checkpoint.parent / folder,
             args.batch_size, args.device, args.seed, args.ddim_steps, args.grid)
