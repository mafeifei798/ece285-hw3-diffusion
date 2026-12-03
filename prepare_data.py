import argparse
import csv
import io
import random
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


def prepare(archive, output):
    image_dir = output / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive) as source:
        entries = sorted(n for n in source.namelist() if n.startswith("data/Histopathology/") and n.lower().endswith(".png"))
        if len(entries) != 5179:
            raise ValueError(f"Expected 5179 Histopathology PNGs, found {len(entries)}")
        rows = []
        for entry in entries:
            name = Path(entry).name
            raw = source.read(entry)
            with Image.open(io.BytesIO(raw)) as image:
                image.load()
            (image_dir / name).write_bytes(raw)
            group = Path(name).stem.split(" (")[0]
            rows.append((name, group))

    groups = sorted({group for _, group in rows})
    random.Random(285).shuffle(groups)
    tenth = round(len(groups) / 10)
    val = set(groups[:tenth])
    test = set(groups[tenth:2 * tenth])
    with (output / "split.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "split"])
        for name, group in rows:
            split = "val" if group in val else "test" if group in test else "train"
            writer.writerow([name, split])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare(args.archive, args.output)
