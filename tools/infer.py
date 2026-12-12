"""Segment all images retained by screening; no labels are used during inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from model import load, ROOT


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--screening',required=True,help='candidates.json from cascade.experiment')
    parser.add_argument('--image-root',required=True)
    parser.add_argument('--output',default='runs/segmentation/predictions.json')
    parser.add_argument('--ap-output',type=Path,help='Optional scored masks before confidence filtering and NMS, for COCO AP')
    parser.add_argument('--architecture',choices=['baseline','dr_hgblock','eca_geoseg','eca_geoseg_v57'],default='eca_geoseg')
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--confidence',type=float,default=0.30)
    parser.add_argument('--nms-iou',type=float,default=0.70)
    parser.add_argument('--max-detections',type=int,default=100)
    args=parser.parse_args()
    target=Path(args.output)
    if args.ap_output and args.ap_output.resolve() in {target.resolve(),target.with_suffix('.audit.json').resolve()}:
        parser.error('--ap-output must be distinct from --output and its audit file')
    import numpy as np
    import torch
    from PIL import Image
    from pycocotools import mask as masks
    from torchvision.transforms import v2
    from torchvision.ops import box_convert
    if not 0<=args.confidence<=1 or not 0<=args.nms_iou<=1 or args.max_detections<1:
        parser.error('Thresholds must be in [0,1] and max-detections must be positive')
    rows=json.loads(Path(args.screening).read_text(encoding='utf-8'))
    selected=[r for r in rows if r['accepted']]
    model,post=load(args.architecture,args.checkpoint,args.device)
    # Preserve the supplied inference sequence and mask postprocessing.
    model.deploy()
    transform=v2.Compose([v2.Resize((640,640),antialias=True),v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
    torch.set_num_threads(4);torch.manual_seed(20261109)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    image_root=Path(args.image_root).resolve()
    predictions=[]
    ap_predictions=[]
    with torch.inference_mode():
        for image_index,row in enumerate(selected):
            path=(image_root/row['filename']).resolve()
            if not path.is_relative_to(image_root):raise ValueError('Image path outside image root')
            with Image.open(path) as image:
                width,height=image.size
                tensor=transform(image.convert('RGB')).unsqueeze(0).to(args.device)
            output=model(tensor)
            scores,indices=output['pred_logits'][0].sigmoid().flatten().topk(
                min(300,output['pred_logits'][0].numel()))
            count=min(args.max_detections,int((scores>=args.confidence).sum()))
            ap_count=min(100,len(scores)) if args.ap_output else 0
            mask_count=max(count,ap_count)
            boxes=box_convert(output['pred_boxes'][0,indices[:mask_count]],in_fmt='cxcywh',out_fmt='xyxy')
            boxes*=torch.tensor([width,height,width,height],device=args.device)
            retained=[]
            for start in range(0,mask_count,8):
                end=min(start+8,mask_count)
                bitmaps=post.process_mask(output['pred_masks'][0,indices[start:end]],boxes[start:end],
                                          [width,height],False)
                for j,bitmap in enumerate(bitmaps.cpu().numpy(),start):
                    for_ap=j<ap_count
                    for_fixed=j<count and bitmap.any()
                    if not (for_ap or for_fixed):continue
                    rle=masks.encode(np.asfortranarray(bitmap,dtype=np.uint8))
                    encoded=dict(size=rle['size'],counts=rle['counts'].decode('ascii'))
                    prediction=dict(sample_id=row['sample_id'],filename=row['filename'],
                                    score=float(scores[j]),segmentation=encoded)
                    if for_ap:
                        ap_predictions.append(prediction)
                    if for_fixed and not (retained and
                            (masks.iou([rle],retained,[False]*len(retained))>args.nms_iou).any()):
                        retained.append(rle)
                        predictions.append(prediction)
            print(f'{image_index+1}/{len(selected)}',flush=True)
    target.parent.mkdir(parents=True,exist_ok=True)
    if args.ap_output:
        args.ap_output.parent.mkdir(parents=True,exist_ok=True)
        args.ap_output.write_text(json.dumps(ap_predictions,indent=2),encoding='utf-8')
    target.write_text(json.dumps(predictions,indent=2),encoding='utf-8')
    checkpoint=Path(args.checkpoint)
    with checkpoint.open('rb') as stream:weight_hash=hashlib.file_digest(stream,'sha256').hexdigest()
    audit=dict(architecture=args.architecture,checkpoint_sha256=weight_hash,images=len(selected),
               confidence=args.confidence,nms_iou=args.nms_iou,max_detections=args.max_detections,
               device=args.device,torch=torch.__version__)
    target.with_suffix('.audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')


if __name__=='__main__':main()
