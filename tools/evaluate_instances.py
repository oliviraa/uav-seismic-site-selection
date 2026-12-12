"""Evaluate predictions against independent manual COCO masks, including false acceptances."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def match(predictions, labels, iou=0.5):
    from pycocotools import mask
    predictions=sorted(predictions,key=lambda p:p['score'],reverse=True)
    unmatched=set(range(len(labels)));hits=0
    if predictions and labels:
        overlaps=mask.iou([p['segmentation'] for p in predictions],labels,[False]*len(labels))
        for row in overlaps:
            if not unmatched:break
            index=max(unmatched,key=lambda i:(row[i],i))
            if row[index]>=iou:unmatched.remove(index);hits+=1
    return hits,len(predictions)-hits,len(labels)-hits


def summarize(rows):
    tp,fp,fn=(sum(r[k] for r in rows) for k in ('tp','fp','fn'))
    ratio=lambda a,b:a/b if b else None
    return dict(images=len(rows),tp=tp,fp=fp,fn=fn,annotated=tp+fn,predicted=tp+fp,
                precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn))


def mask_ap(coco, predictions, image_ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if not image_ids:
        return dict(ap50=None,ap75=None,ap=None)
    if predictions:
        detections=coco.loadRes(predictions)
    else:
        detections=COCO()
        detections.dataset=dict(coco.dataset,annotations=[])
        detections.createIndex()
    evaluator=COCOeval(coco,detections,'segm')
    evaluator.params.imgIds=sorted(image_ids)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    ap,ap50,ap75=map(float,evaluator.stats[:3])
    return {key:value if value>=0 else None for key,value in
            [('ap50',ap50),('ap75',ap75),('ap',ap)]}


def mask_ap_by_group(coco, images, selected, predictions, group_names):
    category_id=next(iter(coco.cats))
    candidates=defaultdict(list)
    for pred in predictions:
        row=selected.get(pred['sample_id'])
        if row is None or pred['filename']!=row['filename']:
            raise ValueError('AP prediction does not match a retained candidate')
        candidates[row['sample_id']].append(dict(
            image_id=images[row['filename']]['id'],category_id=category_id,
            score=pred['score'],segmentation=pred['segmentation']))
    results={}
    for group in group_names:
        rows=[r for r in selected.values() if r['reference_positive']
              and (group=='Total' or r['region']==group)]
        image_ids={images[r['filename']]['id'] for r in rows}
        predictions=[p.copy() for r in rows for p in candidates[r['sample_id']]]
        results[group]=mask_ap(coco,predictions,image_ids)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--ap-predictions',type=Path,help='Optional ranked masks from infer.py --ap-output')
    parser.add_argument('--annotations',required=True,help='Original independent manual COCO instances')
    parser.add_argument('--screening',required=True)
    parser.add_argument('--output',default='runs/segmentation/metrics.json')
    parser.add_argument('--iou',type=float,default=0.50)
    args=parser.parse_args()
    if not 0<=args.iou<=1:parser.error('IoU must be in [0,1]')
    from pycocotools.coco import COCO
    coco=COCO(args.annotations)
    if len(coco.cats)!=1:raise ValueError('Expected one deployment-area foreground category')
    images={im['file_name']:im for im in coco.imgs.values()}
    rows=json.loads(Path(args.screening).read_text(encoding='utf-8'))
    rows=[r for r in rows if r['accepted']]
    selected={r['sample_id']:r for r in rows}
    predicted=defaultdict(list)
    for pred in json.loads(Path(args.predictions).read_text(encoding='utf-8')):
        if pred['sample_id'] not in selected:raise ValueError('Prediction is not in retained candidates')
        if pred['filename']!=selected[pred['sample_id']]['filename']:raise ValueError('Prediction filename mismatch')
        predicted[pred['sample_id']].append(pred)
    details=[]
    for row in rows:
        image=images[row['filename']]
        annotations=[a for a in coco.imgToAnns[image['id']] if not a.get('iscrowd',0) and not a.get('ignore',0)]
        labels=[coco.annToRLE(a) for a in annotations]
        tp,fp,fn=match(predicted[row['sample_id']],labels,args.iou)
        details.append(dict(sample_id=row['sample_id'],region=row['region'],
                            reference_positive=row['reference_positive'],tp=tp,fp=fp,fn=fn))
    positives=[r for r in details if r['reference_positive']]
    summary=dict(table7={name:summarize([r for r in positives if r['region']==name])
                         for name in sorted({r['region'] for r in rows})},
                 all_retained=summarize(details),match_iou=args.iou,
                 screening_false_acceptances=[r for r in details if not r['reference_positive']],per_image=details)
    summary['table7']['Total']=summarize(positives)
    if args.ap_predictions:
        ap_predictions=json.loads(args.ap_predictions.read_text(encoding='utf-8'))
        for name, ap in mask_ap_by_group(coco,images,selected,ap_predictions,summary['table7']).items():
            summary['table7'][name].update(ap)
    target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='per_image'},indent=2))


if __name__=='__main__':main()
