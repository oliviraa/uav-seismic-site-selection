# Source organization

The source was collected from the author's local experiment directories. No repository has been uploaded or published by this preparation step.

| Component | Source directory name | Release organization |
| --- | --- | --- |
| Segmentation | `小论文代码/DEIM_848057852_0310` | Training/evaluation framework, baseline, DR-HGBlock, and DR-HGBlock + EOSD architectures |
| Checkpoint configuration verification | `从远程拷贝来的运行结果/outputs_5090/dfine-s-drc-EdgeLAWDS` | Architecture checked against the saved run parameters; checkpoint used locally for validation only |
| Custom COCO evaluator | `从远程拷贝来的运行结果/pycocoeval-848057852` | Python, C and Cython source retained; no compiled binaries |
| Screening rules | `dual_region_clean_main/vendor` | Original slope, soil and ExG–Otsu functions and required class mappings |
| Simulated maps and references | `dual_region_clean_main/design.py` and `reference.py` | Original surface/soil/window functions and independent reference functions |
| Instance postprocessing and matching | `wetveg_2mm_revision` and `cascade_400_20261210/manual_reference` | Portable inference and manual-mask evaluation entry points |
| Comparison models | `小论文代码/baselines` | Model-specific MMDetection configurations and YOLO architectures |

## Release adaptations

1. Removed experiment outputs, image/annotation data, checkpoints, environment copies, old document-editing scripts and pseudo-label experiments.
2. Retained the three configurations used after removing DFM. Unused experimental startup imports and parser branches were removed; the configured model layers and their computations were retained.
3. Replaced machine-specific dataset/checkpoint paths with CLI arguments. Training registry initialization is explicit, and optional data/profiling imports are delayed for model-only inference.
4. Resolved the training YAML includes into self-contained files and separated `train`, `val`, and `test` paths.
5. Added a CSV-based cascade entry. It builds the original analytic maps and reads the real experiment's candidate coordinates and manual coverage values externally. It does not regenerate a flight route from image filenames.
6. Set the release scenario configuration to 400 candidates, 229/171 per region and 1024 × 1024 image dimensions, following the latest manuscript. Terrain parameters and decision functions come from the saved experimental code. Exact reproduction still requires the corresponding externally held frozen coordinates and labels.
7. Kept inference and annotation matching separate. All retained images, including false acceptances, can be evaluated against independent manual masks.

The source lookup catalogs describe the algorithm's class mapping. They are not image annotations or field raster datasets. Their internal identifiers must not be treated as official CSTDD raster values.


The `eca_geoseg_v57` inference option uses the author's
`dfine-s-drc-EdgeLAWDS-DAttention-DIFF` configuration. Its DAttention,
DIFF and MetaFormer layer implementations are retained from the experiment
source with file headers where present. The previous architecture option
remains available.
