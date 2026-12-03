import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev


def summarize(directory):
    rows = []
    for epoch in (100, 650):
        for grid in ("endpoints", "leading"):
            values = []
            for seed in (286, 287, 288):
                path = directory / f"e{epoch}_{grid}_{seed}" / "metrics.json"
                record = json.loads(path.read_text())
                run = (record["epoch"], record["grid"], record["seed"], record["split"])
                if run != (epoch, grid, seed, "val"):
                    raise ValueError(f"Unexpected validation result in {path}")
                values.append(record)
            fids = [v["fid_ignite_prob1000"] for v in values]
            rows.append({
                "epoch": epoch,
                "grid": grid,
                "fid": mean(fids),
                "fid_sd": stdev(fids),
                "iscore": mean(v["inception_score"] for v in values),
                "white": sum(v["near_white"] for v in values),
                "images": sum(v["images"] for v in values),
            })
    with (directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/grid_validation"))
    summarize(parser.parse_args().directory)
