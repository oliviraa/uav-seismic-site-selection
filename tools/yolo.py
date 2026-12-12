"""Portable CLI for the archived YOLO comparison architectures."""
import argparse
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',choices=['yolov8s','yolo11s','yolo26s'],required=True)
    p.add_argument('--data',required=True,help='External YOLO dataset YAML')
    p.add_argument('--epochs',type=int,default=250)
    p.add_argument('--device',default='0')
    p.add_argument('--output',default='runs/yolo')
    p.add_argument('--checkpoint')
    p.add_argument('--test-only',action='store_true')
    a=p.parse_args()
    from ultralytics import YOLO
    root=Path(__file__).resolve().parents[1]
    model=YOLO(a.checkpoint or str(root/'baselines/yolo'/(a.model+'-seg.yaml')))
    if a.test_only:
        if not a.checkpoint:p.error('--test-only requires --checkpoint')
        model.val(data=a.data,split='test',device=a.device,project=a.output,name=a.model)
    else:
        model.train(data=a.data,epochs=a.epochs,patience=0,task='segment',device=a.device,
                    cache=False,workers=0,project=a.output,name=a.model,exist_ok=True)

if __name__=='__main__':main()
