"""Aggregate evaluation of the open Frag3 validation subset only.
Supply a locally installed, trusted upstream v8-in model and its own weights.
No weights, text, CT or label rasters are included or exported by this command.
"""
import argparse
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
from ct_pair import array, layout

def fingerprint(folder,canvas,covered):
    """Compare every covered input sample to a local 2024 PNG directory."""
    src=hashlib.sha256()
    dst=hashlib.sha256()
    raw=clipped=0
    for j in range(24):
        p=folder/f'{20+j:02d}.png'
        img=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
        if img is None or img.shape!=covered.shape or img.dtype!=np.uint8:
            raise ValueError(f'Unexpected image {p}')
        a=img[covered]
        b=canvas[:,:,j][covered]
        c=np.minimum(a,200)
        raw+=int(np.count_nonzero(a!=b))
        clipped+=int(np.count_nonzero(c!=b))
        src.update(c.tobytes())
        dst.update(b.tobytes())
    return dict(unique_values=int(24*covered.sum()),mismatch_raw=raw,mismatch_clipped=clipped,
                layers_sha256=src.hexdigest(),pack_sha256=dst.hexdigest())

def network_scores(model_dir,inputs):
    # Only import the upstream model if explicitly selected. Install its trusted package separately.
    import torch
    from safetensors.torch import load_file
    from ink8um import InkDetector
    if not torch.cuda.is_available():
        raise ValueError('This optional reproduction path expects a CUDA GPU')
    torch.manual_seed(1283)
    model=InkDetector(**json.loads((model_dir/'config.json').read_bytes()))
    model.load_state_dict(load_file(model_dir/'model.safetensors',device='cpu'),strict=True)
    model.eval().requires_grad_(False)
    model.backbone.to(memory_format=torch.channels_last_3d)
    model.cuda()
    with torch.inference_mode():
        for label,patches in inputs:
            values=np.empty((len(patches),64,64),dtype='f2')
            for j in range(0,len(patches),4):
                a=np.ascontiguousarray(patches[j:j+4].transpose(0,3,1,2))
                x=torch.as_tensor(a,device='cuda').float().mul_(1/255)
                with torch.autocast(device_type='cuda',dtype=torch.float16):
                    z=model(x)
                values[j:j+len(a)]=torch.sigmoid(z).float()[:,0].cpu().numpy()
            yield label,values

def combine(scores,boxes,shape):
    from ink8um.inference import gkern
    if scores.shape!=(len(boxes),64,64) or not np.isfinite(scores).all():
        raise ValueError('Expected one finite 64x64 score field per patch')
    kernel=gkern(64,1)
    kernel=(kernel/kernel.max()).astype('f')
    total=np.zeros(shape,dtype='f')
    count=np.zeros(shape,dtype='f')
    for s,(x,y,x1,y1) in zip(scores,boxes):
        total[y:y1,x:x1]+=kernel*s
        count[y:y1,x:x1]+=1
    return total/np.maximum(count,1.)

def bridge_test(ink,valid,predicted):
    # Axis-aligned paths between distinct 8-connected labelled components.
    # This intentionally reports a failure mode of the reconstruction.
    ids=cv2.connectedComponents((ink&valid).astype('u1'),connectivity=8)[1]
    n=positive=0
    for distance in [10,20,40]:
        for axis in (0,1):
            step=[slice(None,None,3),slice(None,None,3)]
            step[axis]=slice(None,-distance,3)
            a=tuple(step)
            step[axis]=slice(distance,None,3)
            b=tuple(step)
            kernel=np.ones((distance+1,1) if axis==0 else (1,distance+1),'u1')
            def whole(im):
                return cv2.erode(im.astype('u1'),kernel,anchor=(0,0))[a].astype(bool)
            pairs=whole(valid)&(ids[a]>0)&(ids[b]>0)&(ids[a]!=ids[b])
            n+=int(pairs.sum())
            positive+=int((pairs&whole(predicted)).sum())
    return dict(short_paths=n,connected_paths=positive)

def metrics(scores,boxes,cover,pack):
    from sklearn.metrics import roc_auc_score,average_precision_score
    def mask(s):
        x=cv2.imread(str(pack/'val_gt'/('Frag3_'+s+'.png')),0)
        if x is None or x.shape!=cover.shape:raise ValueError('Mismatched reference mask')
        return x>127
    labels=mask('inklabels')
    valid=cover&mask('mask')
    p=combine(scores,boxes,valid.shape)
    y=labels[valid]
    v=p[valid]
    fg=v[y]
    k=len(fg)//5
    threshold=np.partition(fg,k)[k]
    return dict(pixels=len(y),auc=float(roc_auc_score(y,v)),ap=float(average_precision_score(y,v)),
                fpr80=float(np.mean(v[~y]>=threshold)),tpr=float(np.mean(fg>=threshold)),
                **bridge_test(labels,valid,p>=threshold))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack',type=Path,required=True)
    parser.add_argument('--layers',type=Path,help='Directory containing 20.png through 43.png')
    parser.add_argument('--model-dir',type=Path,help='Optional upstream model config and safetensors')
    parser.add_argument('--segment',type=Path,nargs='+',help='Alternative Frag3_images.npy files, in pack order')
    args=parser.parse_args()
    if not args.layers and not args.model_dir:parser.error('Choose --layers or --model-dir')
    if args.segment and not args.model_dir:parser.error('Comparison requires --model-dir')
    canvas,valid,boxes,sl=layout(args.pack,'val','Frag3')
    if args.layers:print(json.dumps(fingerprint(args.layers,canvas,valid),indent=2))
    if args.model_dir:
        original=array(args.pack/'val_images.npy')[sl]
        inputs=[('pack',original)]
        for idx,file in enumerate(args.segment or []):
            patches=array(file)
            if patches.shape!=original.shape or patches.dtype!=original.dtype:
                raise ValueError('Expected a segment array of the same size as the original subset')
            inputs.append((f'variant_{idx+1}',patches))
        for name,scores in network_scores(args.model_dir,inputs):
            print(json.dumps({name:metrics(scores,boxes,valid,args.pack)},indent=2),flush=True)

if __name__=='__main__':main()
