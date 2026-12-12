"""Construct the supplied paper architecture and load an externally supplied checkpoint strictly."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SEGMENTATION = ROOT / 'segmentation'
sys.path.insert(0, str(SEGMENTATION))


def load(architecture='eca_geoseg', checkpoint=None, device='cpu'):
    import torch
    from engine.extre_module.tasks import DEIM_MG
    from engine.deim.postprocessor import SegPostProcessor
    architecture_path = SEGMENTATION / 'configs' / 'architecture' / (architecture + '.yaml')
    model = DEIM_MG(str(architecture_path), num_classes=1, eval_spatial_size=[640, 640])
    if checkpoint is not None:
        content = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if 'ema' in content and content['ema'] is not None:
            state = content['ema']['module']
        elif 'model' in content:
            state = content['model']
        else:
            state = content
        model.load_state_dict(state, strict=True)
    model.to(device).eval()
    post = SegPostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=300,
        remap_mscoco_category=False, eval_spatial_size=[640, 640], eval_mask_ratio=4)
    return model, post
