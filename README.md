# ECA GeoSeg Cascade

Code for  slope–soil–vegetation cascade screening and UAV image segmentation of candidate seismic source deployment areas.

The final model uses **DR-HGBlock and EOSD-Module**, with the baseline Transformer encoder. DFM-Block is not used by any of the three supplied model configurations.

This repository contains source code, configuration files, soil-class lookup rules, and tests. Images, manual annotations, candidate records, raster datasets, checkpoints, prediction files, and experiment outputs are not included. See [中文说明](README_zh.md) for Chinese instructions.

## Contents

| Directory | Purpose |
| --- | --- |
| `segmentation/` | Supplied DEIM training framework and three paper architectures |
| `cascade/` | Slope, soil and ExG–Otsu screening; analytic terrain and independent references |
| `configs/cascade_400.json` | 400 candidates, A/B counts 229/171, 1024 × 1024 images, 10 m DEM and 30 m soil grids |
| `tools/` | Training, inference, instance evaluation, model checking, data overlap checking, and comparison-model CLIs |
| `baselines/` | Five MMDetection configurations and YOLOv8s/11s/26s segmentation architectures |
| `third_party/` | Custom COCO evaluator source and retained upstream license texts |
| `templates/` | Empty input manifest and external-data directory layout |
| `tests/` | Synthetic screening and mask-matching tests |

## Installation

Use Python 3.11 or 3.12 in a virtual environment. Basic cascade screening requires:

```bash
python -m pip install -r requirements.txt
```

For segmentation training/inference, install a PyTorch build appropriate for the GPU, then the remaining dependencies. The requirements record the original training versions, PyTorch 2.8.0 and torchvision 0.23.0.

```bash
python -m pip install -r requirements-segmentation.txt
python -m pip install ./third_party/pycocoeval-848057852
```

The custom COCO evaluator builds a C/Cython extension and requires a C compiler. `rasterio` is optional for the GeoTIFF data-source interface; simulated-region screening does not require it. No model weights are downloaded by the main model construction/inference commands.

## Model training and benchmark evaluation

Supply a COCO instance-segmentation dataset with one foreground class. The layout is listed in `templates/annotation_layout.txt`. Keep the original training, validation and test split files separate.

```bash
python tools/train.py --architecture eca_geoseg --data-root data/benchmark --output runs/eca_geoseg --device cuda:0
python tools/train.py --architecture eca_geoseg --data-root data/benchmark --checkpoint weights/eca_geoseg.pth --test-only --output runs/test --device cuda:0
```

Select `baseline`, `dr_hgblock`, or `eca_geoseg` to run the three successive configurations. Validation uses `val`; `--test-only` uses `test`. `--checkpoint` initializes training from the supplied checkpoint or loads it for evaluation. Without it, training starts from the configured random initialization; pretrained weights are not bundled.

Check a model and an optional external checkpoint:

```bash
python tools/model_info.py --architecture eca_geoseg --checkpoint weights/eca_geoseg.pth --forward
```

DR-HGBlock has training-time branches that are fused for deployment. The tool reports parameter counts before and after fusion separately.

## Cascade screening

Prepare an external CSV using the header in `templates/candidates.csv`:

| Field | Meaning |
| --- | --- |
| `sample_id` | Unique candidate identifier |
| `region` | `A` or `B` |
| `filename` | Image path relative to `--image-root` |
| `x_m`, `y_m` | Original simulated candidate coordinates in local meters |
| `vegetation_cover_gt` | Independently annotated vegetation cover, as a fraction in [0, 1] |

Use the frozen candidate coordinates and manual labels from the experiment. The program does not infer reference cover from its own vegetation predictions or silently create replacement candidate positions.

```bash
python -m cascade.experiment --config configs/cascade_400.json --manifest data/cascade/candidates.csv --image-root data/cascade/images --native-image-size --output runs/cascade
```

Reference labels are calculated and fixed before screening: slope from analytic derivatives, soil from independent cell counts, and vegetation from the supplied manual values. The program compares full evaluation with early exit, reports seven constraint combinations, and exports `screening.json`, `screening.csv`, and `candidates.json`. The 210 × 210 m windows align 21 × 21 DEM cells with 7 × 7 soil cells. Soil identifiers are internal lookup codes, not official CSTDD raster codes.

## Segmentation of retained images

```bash
python tools/infer.py --architecture eca_geoseg_v57 --checkpoint weights/eca_geoseg_v57.pth --screening runs/cascade/candidates.json --image-root data/cascade/images --output runs/segmentation/predictions.json --ap-output runs/segmentation/ap_predictions.json --device cuda:0
python tools/evaluate_instances.py --predictions runs/segmentation/predictions.json --annotations data/cascade/instances.json --screening runs/cascade/candidates.json --output runs/segmentation/metrics.json --ap-predictions runs/segmentation/ap_predictions.json
```

Inference uses 640 × 640 inputs, confidence ≥ 0.30, mask NMS IoU 0.70, and at most 100 detections per image. Evaluation uses one-to-one mask matching at IoU ≥ 0.50. It reports retained reference-positive images and **all retained images**, including screening false acceptances, separately. Predictions are matched only against externally supplied manual COCO masks; no pseudo-label generation is included.

For Table 7, the optional AP output saves up to 100 scored masks per image at the original image resolution, before confidence filtering and mask NMS. COCO mask AP50, AP75 and AP (IoU 0.50 to 0.95 in 0.05 steps) are computed on retained reference-positive images for A, B and the pooled set. The fixed-threshold metrics still use the regular predictions file.

The revised B experiment replaces the images linked to 25 existing candidate IDs. To reproduce it, use the revised external manifest with the original coordinates for those IDs and the new image filenames and independently annotated vegetation cover. Supply the matching manual instance annotations. The run still uses 229 A and 171 B candidates. The candidate windows stay fixed when `--native-image-size` reads the original image dimensions. Select `eca_geoseg_v57` with the matching DAttention–DIFF checkpoint for revised Table 7. The existing `eca_geoseg` option continues to accept its own checkpoint.

## Data independence check

```bash
python tools/check_data_independence.py --benchmark-root data/benchmark/images --cascade-root data/cascade/images --manifest data/cascade/candidates.csv
```

This checks exact file-content overlap. Acquisition locations/flight records are also needed to establish spatial independence; image hashing alone cannot detect overlap between different crops of the same scene.

## Comparison models

Run comparison models in their own framework environments. The archived local versions are MMDetection 3.x, Ultralytics 8.3.163 for YOLOv8/11, and Ultralytics 8.4.54 for YOLO26. The framework source is not duplicated here; the supplied configurations are extracted from the local experiment repositories.

```bash
python tools/mmdet.py --model mask2former --data-root data/benchmark --output runs/mask2former
python tools/mmdet.py --model mask2former --data-root data/benchmark --checkpoint weights/mask2former.pth --test-only
python tools/yolo.py --model yolov8s --data data/yolo/dataset.yaml --epochs 250
python tools/yolo.py --model yolo26s --data data/yolo/dataset.yaml --checkpoint weights/yolo26s.pt --test-only
```

The YOLO CLI retains the local v8/11 script default of 250 epochs. Set `--epochs` from the relevant run record for other experiments; this default is not a claim that every comparison model used an identical schedule. MMDetection pipelines retain their original model-specific settings, with dataset paths supplied at runtime.

## Checks and provenance

```bash
python -m unittest discover -s tests -v
```

See [source organization](docs/SOURCE_ORGANIZATION.md) and [validation](docs/VALIDATION.md). Exact numerical reproduction requires the externally held images, manual annotations, frozen candidate manifest and corresponding checkpoints. Reported counts and accuracy values are recomputed from those inputs rather than hardcoded.

Upstream copyright notices are retained. The DEIM license is in `segmentation/LICENSE`; additional license texts and attribution are in `third_party/` and [NOTICE.md](NOTICE.md).
