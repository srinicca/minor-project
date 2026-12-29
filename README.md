# Flood mapping with a small model and missing camera data

Final-year project by Srinicca Ohri and Vanshika Jain (IT, Indira Gandhi Delhi Technical University for Women).

We train a small neural network to find water in satellite images. Then we ask two things:

1. What happens when the camera (optical) images are missing and only radar and elevation are left?
2. Does shrinking the model (from FP32 to INT8 numbers) make that loss worse?

## Results so far

Water IoU, mean ± standard deviation over five training runs (seeds 42 to 46). Higher is better; 1.0 is perfect.

| Tiles | Model | All inputs | Optical removed |
| --- | --- | --- | --- |
| Test (90 tiles) | FP32 | 0.739 ± 0.011 | 0.645 ± 0.016 |
| Test (90 tiles) | INT8 | 0.739 ± 0.012 | 0.634 ± 0.025 |
| Bolivia (15 tiles, flood not used in training) | FP32 | 0.734 ± 0.029 | 0.402 ± 0.008 |
| Bolivia (15 tiles, flood not used in training) | INT8 | 0.729 ± 0.032 | 0.354 ± 0.034 |

- Losing the optical images hurts a lot, most of all on Bolivia.
- INT8 loses a little more than FP32 when optical is missing: 0.0105 ± 0.0085 IoU on the test tiles (p ≈ 0.052) and 0.043 ± 0.032 on Bolivia (p ≈ 0.039).
- The INT8 model file is about 3.1 times smaller (1.26 against 3.94 MiB).

These are early findings, not proof. There are only five training runs and one unseen flood, and the p-values are not corrected for multiple tests. The test tiles come from the same flood events as the training tiles.

## Notebooks

They were written for Kaggle. Use them in this order.

| Notebook | What it does |
| --- | --- |
| `sen1floods11.ipynb` | First look at the data and early trials. Kept for history; its scores are replaced by the notebooks below. |
| `data_prep_training_corrected.ipynb` | Checks the data, the split and the channel order, then trains one model. |
| `five-seed-paired-ptq.ipynb` | Trains the five models, makes the INT8 versions and scores them on the test tiles. |
| `bolivia-checkpoint-inference.ipynb` | Scores the five saved models on Bolivia. |
| `extra-analyses-minor-project.ipynb` | Extra checks: elevation channel, INT8 calibration, example figure and speed. |
| `save_flood_maps.ipynb` | Saves every flood map as a file for later work. |

## Save the flood maps

1. Open `save_flood_maps.ipynb` in Kaggle.
2. Use **Add Input** to add the [Sen1Floods11 8-channel dataset](https://www.kaggle.com/datasets/oindrieelmondal/sen1floods11-8-channel-remote-sensing-dataset).
3. Use **Add Input** to add `project_results_backup.zip`. This is the zip of the `five_fp32` folder made by `five-seed-paired-ptq.ipynb`. It is not stored in this repo.
4. Turn Internet **on** and press **Run All**. No GPU is needed.
5. Read the last lines of section 6. If a setting says `DOES NOT MATCH`, do not use those maps yet.

You get two files:

- `flood_maps.zip` (about 16 MB): the maps. This is the one to use for later work.
- `water_scores.zip` (about 1.2 GB): how strongly each model leaned towards water at each pixel. Only needed if you want to change the cut-off. These scores are not checked probabilities.

### What is inside `flood_maps.zip`

```
fp32_full/            FP32 model, all inputs
fp32_no_optical/      FP32 model, optical removed
int8_full/            INT8 model, all inputs
int8_no_optical/      INT8 model, optical removed
reference/            hand-drawn answer for each tile
tiles.csv             tile name, flood event, split, position, pixel area
score_check.csv       scores of these files against the saved scores
run_info.json         software versions and settings
preview.png           a quick look at three tiles
```

Each folder has one GeoTIFF per tile, such as `India_1018327.tif`, for 194 tiles: 89 validation, 90 test and 15 Bolivia. Training tiles are left out because the models have already seen them. The validation tiles were used to pick the best training epoch, so report results on test and Bolivia only.

Model maps have five bands, one per seed (band 1 is seed 42, band 5 is seed 46). `reference` has one band.

| Pixel value | Meaning |
| --- | --- |
| 0 | land |
| 1 | flood water |
| 2 | permanent water, such as a river or lake |
| 255 | no data |

The model only finds water. A water pixel is called "permanent" when the JRC permanent water layer that ships with Sen1Floods11 says so, and "flood" otherwise. To compare with the IoU table above, count both 1 and 2 as water.

### Use the maps

The maps carry their position on Earth (EPSG:4326), so they can be laid over other map layers.

```python
import numpy as np, pandas as pd, rasterio
from zipfile import ZipFile

ZipFile('flood_maps.zip').extractall('flood_maps')     # change the path if needed
tiles = pd.read_csv('flood_maps/tiles.csv').set_index('name')

name = 'India_1018327'
with rasterio.open(f'flood_maps/fp32_full/{name}.tif') as f:
    model = f.read()                                   # shape (5, 512, 512), one band per seed
with rasterio.open(f'flood_maps/reference/{name}.tif') as f:
    answer = f.read(1)

ok = answer != 255                                     # only score pixels that have an answer
flood = (model == 1) & ok
hectares = flood.sum(axis=(1, 2)) * tiles.loc[name, 'pixel_area_m2'] / 10_000
print(hectares)                                        # one flood area per seed
```

Use `pixel_area_m2` for areas. A pixel is not exactly 10 m by 10 m, because it gets narrower away from the equator.

## Data

[Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) ([paper](https://openaccess.thecvf.com/content_CVPRW_2020/html/w11/Bonafilia_Sen1Floods11_A_Georeferenced_Dataset_to_Train_and_Test_Deep_Learning_CVPRW_2020_paper.html)): 446 hand-labelled tiles of 512 × 512 pixels from 11 floods. We use the official split of 252 training, 89 validation, 90 test and 15 Bolivia tiles, not the split files in the Kaggle copy.

| Channel in the Kaggle copy | What it is | Used |
| --- | --- | --- |
| 1 to 4 | Sentinel-2 red, green, blue, near infrared | yes |
| 5 and 6 | Sentinel-1 radar VV, VH | yes |
| 7 | Elevation. It follows the Copernicus elevation map on 11 checked tiles (correlation 0.76 to 1.00), but the exact source is unknown | yes |
| 8 | Not confirmed | no |

## Model

A U-Net with a MobileNetV3-Small encoder and two entry branches, one for optical and one for radar plus elevation. In training, the optical channels were hidden for half of the samples at random. INT8 versions are made after training with PyTorch FX post-training quantization, using 40 training tiles.

## Known issue

INT8 models are rebuilt from the FP32 files on each run. On a newer PyTorch, with a stand-in elevation layer, INT8 scores came out different from the saved ones in two rebuilds, mostly when optical was missing. The largest gaps were 0.13 and 0.17 IoU, both on Bolivia. FP32 scores stayed the same to within 0.0015. We have not found the cause yet, so check section 6 of `save_flood_maps.ipynb` before using the INT8 maps.
