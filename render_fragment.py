"""Regenerate the Frag3 validation inputs from the original, co-registered 54 keV scan.
Input is an ordered PPM and a local level-0 Zarr v2 array, optionally split among roots.
No IR photographs, annotations, detector scores or network access are used here.
"""
import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from numcodecs import Blosc
from ct_pair import digest, layout, write_variant
from sampling import check_source, interpolate, project, read_ppm, surface_points

REFERENCE_ID = '20230215142309'
REFERENCE_SHAPE = (6656,1440,6312)
PPM_SHA256 = '61863c8c5551c8a6b567189629f78aba1dca165e0748a0ed95e5e39dc2653644'
FACTOR = 7.91/3.24
LAYERS = tuple(range(20,44))

def blocks(lo,hi,chunk):
    return itertools.product(*(range(int(a)//chunk,(int(b)-1)//chunk+1)
                               for a,b in zip(lo,hi)))

class CT:
    """Read exactly the required little-endian Blosc 3-D blocks. Missing blocks are errors."""
    def __init__(self,roots):
        self.roots = [Path(p) for p in roots]
        meta = [json.loads((p/'.zarray').read_bytes()) for p in self.roots if (p/'.zarray').is_file()]
        if not meta or any(m != meta[0] for m in meta):
            raise ValueError('Provide a level-0 .zarray and only matching supplemental roots')
        m = meta[0]
        if (m.get('zarr_format')!=2 or m.get('dimension_separator')!='/' or
            m.get('order')!='C' or m.get('dtype')!='<u2' or m.get('filters') or
            m.get('chunks')!=[128]*3 or m.get('compressor',{}).get('id')!='blosc'):
            raise ValueError('Expected the native little-endian uint16 level-0 Zarr format')
        self.shape = np.asarray(m['shape'],dtype=int)
        self.chunk = 128
        self.decoder = Blosc()
        self.block = lru_cache(maxsize=48)(self._block)

    def _block(self,t):
        name = '/'.join(map(str,t))
        paths = [root/name for root in self.roots if (root/name).is_file()]
        if not paths:
            raise FileNotFoundError(f'Missing block {name}')
        if len(paths)>1 and len({digest(p) for p in paths})!=1:
            raise ValueError(f'Conflicting copies of {name}')
        data = self.decoder.decode(paths[0].read_bytes())
        return np.frombuffer(data,dtype='<u2').reshape((self.chunk,)*3)

    def roi(self,lo,hi):
        out = np.empty(tuple(hi-lo),dtype='<u2')
        for t in blocks(lo,hi,self.chunk):
            origin = np.asarray(t)*self.chunk
            start = np.maximum(origin,lo)
            stop = np.minimum(origin+self.chunk,hi)
            def window(base):
                return tuple(slice(a,b) for a,b in zip(start-base,stop-base))
            out[window(lo)] = self.block(t)[window(origin)]
        return out

def windows(surface,shape,dims,layers=LAYERS,factor=FACTOR,side=64,*,replay_negative_z=False):
    """Bound the working set at chart seams without filling gaps."""
    dims=np.asarray(dims)
    def visit(y,x,h,w):
        yy,xx=np.mgrid[y:y+h,x:x+w]
        p,n,valid=surface_points(surface,yy,xx,factor)
        if not valid.any():return
        p=p[valid];n=n[valid]
        extremes=project(p,n,[min(layers),max(layers)],factor)
        lo=np.maximum(0,np.floor(extremes.min((0,1))).astype(int))
        hi=np.minimum(dims,np.floor(extremes.max((0,1))).astype(int)+2)
        # Diagnostic replay only. Entire UV windows may project below slice zero.
        # The repair keeps the native support policy and never enables this option.
        if replay_negative_z and lo[0] == 0:
            hi[0] = max(2, hi[0])
        if (hi-lo<2).any():return
        if (hi-lo).max()>232 and (h>1 or w>1):
            dh=(h+1)//2;dw=(w+1)//2
            for j in range(0,h,dh):
                for i in range(0,w,dw):
                    yield from visit(y+j,x+i,min(h-j,dh),min(w-i,dw))
            return
        yield yy[valid],xx[valid],p,n,lo,hi
    for y in range(0,shape[0],side):
        for x in range(0,shape[1],side):
            yield from visit(y,x,min(shape[0]-y,side),min(shape[1]-x,side))

def render(ct,surface,shape,clip=200,layers=LAYERS,factor=FACTOR):
    """Produce the input canvas and the number of physically sampled layers per pixel."""
    canvas=np.zeros((*shape,len(layers)),dtype='u1')
    support=np.zeros(shape,dtype='u1')
    for y,x,p,n,lo,hi in windows(surface,shape,ct.shape,layers,factor):
        q=project(p,n,layers,factor)
        v,inside=interpolate(ct.roi(lo,hi),q,lo)
        canvas[y,x]=np.minimum(v,clip)
        support[y,x]=inside.sum(-1)
    return canvas,support

def main(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--ppm',type=Path,required=True)
    cli.add_argument('--meta',type=Path,required=True,help='meta.json for the native TIFF volume')
    cli.add_argument('--zarr',type=Path,nargs='+',required=True,help='level 0 directories')
    cli.add_argument('--pack',type=Path)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--mode',choices=('plan','segment','full'),default='segment')
    args=cli.parse_args(argv)
    if args.mode!='plan' and args.pack is None:
        cli.error('--pack is required when writing patches')
    ct=CT(args.zarr)
    check_source(args.meta,ct.shape,54,REFERENCE_ID)
    if tuple(ct.shape)!=REFERENCE_SHAPE:
        raise ValueError('Unexpected scan shape')
    if digest(args.ppm)!=PPM_SHA256:
        raise ValueError('This PPM does not match the identified 54 keV surface')
    surface=read_ppm(args.ppm)
    shape=tuple(int(s/FACTOR) for s in surface.shape[:2])
    if shape!=(3115,2150):
        raise ValueError('Unexpected surface extent')
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    if args.mode=='plan':
        required=set()
        for *_,lo,hi in windows(surface,shape,ct.shape):
            required.update(blocks(lo,hi,ct.chunk))
        with (out/'chunks.txt').open('x',encoding='utf-8') as f:
            for t in sorted(required):print('/'.join(map(str,t)),file=f)
        print(f'{len(required)} required level-0 blocks')
        return
    report=out/'render.json'
    if report.exists():raise FileExistsError(report)
    original,valid,boxes,sl=layout(args.pack,'val','Frag3')
    if valid.shape!=shape:
        raise ValueError('Unexpected patch layout')
    canvas,support=render(ct,surface,shape)
    if np.mean(support[valid]==24)<.98:
        raise ValueError('Insufficient volume support')
    standalone=args.mode=='segment'
    target=out/('Frag3_images.npy' if standalone else 'val_images.npy')
    checksum=write_variant(target,canvas,boxes,args.pack,'val',sl,standalone)
    stats=dict(segment='Frag3',volume_id=REFERENCE_ID,patches=len(boxes),
               spatial_pixels=int(valid.sum()),supported_samples=int(support[valid].sum()),
               input_values=int(valid.sum()*24),
               changed=int(np.count_nonzero(original[valid]!=canvas[valid])),
               variant_sha256=checksum,mode=args.mode)
    with report.open('x',encoding='utf-8') as f:json.dump(stats,f,indent=2)
    print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
