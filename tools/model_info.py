"""Check model construction and optionally run a 640 by 640 forward pass."""
import argparse
import json
from model import load

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--architecture',choices=['baseline','dr_hgblock','eca_geoseg'],default='eca_geoseg')
    p.add_argument('--checkpoint')
    p.add_argument('--device',default='cpu')
    p.add_argument('--forward',action='store_true')
    a=p.parse_args()
    import torch
    model,_=load(a.architecture,a.checkpoint,a.device)
    info={'architecture':a.architecture,'training_parameters':sum(p.numel() for p in model.parameters()),
          'strict_checkpoint_loaded':a.checkpoint is not None}
    model.deploy()
    info['deployed_parameters']=sum(p.numel() for p in model.parameters())
    if a.forward:
        torch.set_num_threads(4)
        with torch.inference_mode():out=model(torch.zeros(1,3,640,640,device=a.device))
        info['outputs']={k:list(v.shape) for k,v in out.items() if hasattr(v,'shape')}
    print(json.dumps(info,indent=2))

if __name__=='__main__':main()
