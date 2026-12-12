# Validation

Validation performed for this code-only package on 11 December 2026:

- 12 synthetic tests passed: slope/vegetation cutoffs, strict soil majority, missing-data rejection, early exit without image access, analytic derivatives against numerical derivatives, reference independence, full-versus-cascade agreement, confusion metrics, and instance matching including duplicate predictions and empty references.
- The final architecture loaded the author's local `dfine-s-drc-EdgeLAWDS/best_stg2.pth` with `strict=True`, with no missing or unexpected keys. The checkpoint is not included.
- A CPU forward pass with a 1 × 3 × 640 × 640 tensor returned logits `[1,300,1]`, boxes `[1,300,4]`, and masks `[1,300,160,160]`.
- Baseline and DR-HGBlock-only construction and deployment completed. Eight command-line help entries and a synthetic-image inference/evaluation round trip also passed.
- The final model has 13,929,027 parameters before deployment fusion and 12,684,189 afterward (approximately 12.7M). These are distinct counts because DR-HGBlock fuses its training branches for inference.

The CPU model check used Python 3.12.14, PyTorch 2.6.0+cpu and torchvision 0.21.0+cpu, using existing local test dependencies. The training requirements preserve the original PyTorch 2.8.0 / torchvision 0.23.0 versions. No new training run or full image-dataset evaluation was performed while preparing this package. Comparison-framework training runs were not repeated.

The package is checked for source/configuration integrity and absence of image, annotation, checkpoint, compiled-library and result artifacts before delivery. Exact paper results require the external experimental inputs described in the README.


## Revised Table 6 and Table 7

- The screening CLI reproduced the screening decisions and reference labels for all 400 candidates using the external revised manifest and the original image pixels.
- The v57 architecture strictly loaded the local DAttention–DIFF checkpoint. On one revised B image, the 100 ranked masks and the two fixed-threshold masks matched the saved experiment outputs, including their scores.
- The updated evaluator reproduced the A, B and pooled AP50, AP75, AP, precision, recall and F1 from the archived predictions and manual annotations.
- All 12 existing tests passed. Input images, annotations, manifests, checkpoints and prediction files remain external to this code archive.
