"""Use the archived comparison-model configs in an installed MMDetection environment."""
import argparse
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['mask2former','solov2','mask_rcnn','condinst','htc'],required=True)
    p.add_argument('--data-root',required=True)
    p.add_argument('--output',default='runs/mmdet')
    p.add_argument('--checkpoint')
    p.add_argument('--test-only',action='store_true')
    a=p.parse_args()
    from mmengine.config import Config
    from mmengine.runner import Runner
    from mmdet.utils import register_all_modules
    register_all_modules()
    root=Path(__file__).resolve().parents[1]
    models=json.loads((root/'baselines/models.json').read_text())
    cfg=Config.fromfile(root/'baselines/mmdetection_configs'/models[a.model])
    data=Path(a.data_root).resolve().as_posix()+'/'
    cfg.data_root=data;cfg.work_dir=str(Path(a.output).resolve())
    def dataset(d,split):
        if 'dataset' in d:dataset(d['dataset'],split)
        elif 'datasets' in d:
            for item in d['datasets']:dataset(item,split)
        else:
            d.update(data_root=data,ann_file=f'annotations/instances_{split}.json',
                     data_prefix=dict(img=f'images/{split}/'),metainfo=dict(classes=('target',)))
    for key,split in [('train_dataloader','train'),('val_dataloader','val'),('test_dataloader','test')]:
        if key in cfg:dataset(cfg[key]['dataset'],split)
    for key,split in [('val_evaluator','val'),('test_evaluator','test')]:
        if key in cfg:
            items=cfg[key] if isinstance(cfg[key],list) else [cfg[key]]
            for item in items:
                if 'CocoMetric' in item.get('type',''):
                    item.update(ann_file=data+f'annotations/instances_{split}.json',format_only=False)
    if a.checkpoint:cfg.load_from=str(Path(a.checkpoint).resolve())
    if a.test_only and not a.checkpoint:p.error('--test-only requires --checkpoint')
    runner=Runner.from_cfg(cfg)
    runner.test() if a.test_only else runner.train()

if __name__=='__main__':main()
