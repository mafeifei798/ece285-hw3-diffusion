# ECE 285 HW3 — Generating histopathology patches

This project trains a diffusion model on histopathology patches and compares two 50-step DDIM samplers. The [validation results](runs/grid_validation/summary.csv) and [final test scores](runs/grid_validation/test/metrics.json) accompany the code.

## Data and baseline

Install the packages in `requirements.txt`, then run these commands from the project root. The first command extracts the 5,179 Histopathology patches from the [Kaggle dataset](https://www.kaggle.com/datasets/rushilprajapati/data-final). Skip it if `data/images/` is already populated.

```sh
python prepare_data.py /path/to/data-final.zip
python train.py --device cuda
python evaluate.py runs/ddpm/best.pt --device cuda --split val
python evaluate.py runs/ddpm/best.pt --device cuda --split test
```

The [split file](data/split.csv) keeps patches with the same image number together (seed 285). It lists 4,144 training images, 513 validation images and 522 test images. The loader resizes them to 64 × 64 RGB and scales them to [−1, 1].

The baseline trains for 100 epochs with 200 diffusion steps. It keeps the moving-average weights with the lowest validation loss in `runs/ddpm/best.pt`. Each evaluation generates one patch per real image and saves the first 16 in `samples.png`. FID and IS follow the [Ignite tutorial](https://pytorch-ignite.ai/blog/gan-evaluation-with-fid-and-is/), using a 299 × 299 bilinear resize and Inception class probabilities.

## Longer runs and sampling

```sh
python compare.py all --device cuda
python compare.py grids --device cuda
```

The first command uses the saved baseline checkpoint and trains R1 and R2 from scratch. R1 keeps the baseline network and trains for 650 epochs with flips, quarter turns and EMA decay 0.9995. R2 uses a larger U-Net and a 1,000-step diffusion schedule. The script compares the checkpoints from epochs 100, 200, 300, 400, 500, 600 and 650. The validation scores, selected run and real-image reference are in `runs/comparison/`. To run the stages separately, use `r1`, `r2` and `finish` in place of `all`. An interrupted training run resumes from its latest snapshot.

The second command uses the R2 checkpoints at epochs 100 and 650. It compares two grids starting at 999 (`--grid endpoints`) and 980 (`--grid leading`) on seeds 286, 287 and 288. The lowest mean validation FID selects the configuration for test seed 289. The original baseline test used 200 DDPM steps.

## Reproducing the report numbers

Run `python summarize_grids.py` to rebuild [Table 1](runs/grid_validation/summary.csv) from the 12 saved validation results. It averages FID and IS across seeds, reports the sample standard deviation of FID and sums the near-white counts.

For the first-step clipping check in Section 3, run `python first_step.py` with both R2 checkpoints in `runs/r2/`. It prints the [per-seed counts](runs/grid_validation/first_step.json) on CPU. At epoch 650 the same 96 noise draws give 1,179,648 RGB values per grid. At timestep 999, 639,296 exceeded +1 (54.2%) and 535,538 fell below −1 (45.4%). At timestep 980 the counts were 3,748 (0.32%) and 1,647 (0.14%).
