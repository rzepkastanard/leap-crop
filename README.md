# Open-Vocabulary Multispectral Crop Disease Detection and Severity Grading via Vision-Language Priors and Reinforcement-Learned Band Selection

**Five wavelengths · crop disease evidence · ordinal severity**

This repository contains research components for reading multispectral rice imagery and exploring ordinal severity predictions. The available implementation includes a wavelength-aware patch encoder, an ordinal head, interval search, metrics, and data readers. It does not yet contain the full LEAP system: the frozen vision and language towers, query-conditioned acquisition policy, and pattern-based calibration are not implemented. Reported paper results and coverage guarantees have not been verified here.

## The five-band input

The rice BLB D1 imagery stores channels in this order:

| Channel | Centre (nm) | Full width (nm) |
| --- | ---: | ---: |
| Blue | 450 | 32 |
| Green | 560 | 32 |
| Red | 650 | 32 |
| Red edge | 730 | 32 |
| Near infrared | 840 | 52 |

The values are the sensor coordinates used by the reader. `RiceBLBDataset` checks that each image has five bands, pairs it with a mask by patch number, and returns the original pixel labels. D2 and D3 include vegetation-index channels and are not accepted by this reader.

## From the source files to a batch

The official dataset locations are listed in [dataset_urls.txt](dataset_urls.txt). Obtain the D1 files and keep their split directories together:

```text
D1/
├── train/          image_patch_<number>.tif
├── train_labels/   label_patch_<number>.tif
├── val/            image_patch_<number>.tif
├── val_labels/     label_patch_<number>.tif
├── test/           image_patch_<number>.tif
└── test_labels/    label_patch_<number>.tif
```

Install the Python dependencies:

```bash
python3 -m pip install -r code/requirements.txt
```

For a D1 directory placed at `data/D1`, inspect a training patch from the repository root:

```bash
PYTHONPATH=code python3 -c 'from leap.rice import RiceBLBDataset; data = RiceBLBDataset("data/D1", "train"); patch = data[0]; print(len(data), patch["patch"].shape, patch["mask"].shape)'
```

The returned image has channel-first shape `(5, height, width)`. Mask values are `0` unlabeled, `1` other, `2` low severity, `3` high severity, and `4` healthy. These are **pixel categories**, not patch-level ordinal grades.

The data source lists 1,299 training, 277 validation, and 281 test images; the manuscript reports 1,299, 279, and 279. The reader retains the supplied split and does not infer site separation.

## Severity requires its own labels

`RiceBLBOrdinalDataset` takes the D1 directory, a split, an annotation CSV, and the number of ordinal grades. The CSV must have `patch_id` and `grade` columns, with grades in `1..K`. Only listed patches are selected. Establish the source and scale of those annotations before training; segmentation masks are not converted into grades automatically.

`train_dataset` in `leap.training` accepts this dataset and explicit `TrainingOptions`. The current patch encoder and training settings are engineering choices where the manuscript does not specify sufficient detail. They do not reproduce the full paper training procedure.

For prepared arrays, `PatchDataset` also reads NPZ files containing `patches` in `N,C,H,W` order, `grades`, `centres_nm`, and `fwhm_nm`.

## What the files cover

| Path | Purpose |
| --- | --- |
| `code/leap/rice.py` | Rice D1 TIFF and mask reader; explicit ordinal-label reader |
| `code/leap/data.py` | Band metadata and NPZ reader |
| `code/leap/model.py` | Wavelength-aware patch encoder and cumulative-link head |
| `code/leap/intervals.py` | Shortest contiguous interval search and nestedness diagnostic |
| `code/leap/metrics.py` | Ordinal and interval metrics |
| `code/leap/training.py` | Training loop for explicitly supplied ordinal labels |
| `claim_to_code.json` | Manuscript claims, code locations, and unresolved items |
| `verification_report.json` | Scope and results of completed checks |
| `integrity_manifest.json` | File hashes and integrity checks |

Two official rice image/mask pairs, one from the training split and one from the test split, have been read and passed through the partial model. The full data collection, manuscript-specific splits, and real-data ordinal training remain unverified. No automated test files are included in this repository.

The shortest-interval family can be non-nested. The interval diagnostic does not establish conformal coverage. DiaMOS is an RGB pear dataset; the four-band rice, wheat, and auxiliary resources do not yet have validated dataset-specific readers here.

The rice BLB dataset is distributed under CC BY 4.0. Data are obtained from their original providers and are not included in this repository.
