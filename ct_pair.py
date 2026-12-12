"""Check and rebuild a 24-layer CT patch set from a registered 65-layer reference.
Pure CPU. The algorithm never reads ink labels, IR images, or detector predictions.
Coordinates are (row, column, depth) internally. Reported displacements are (x, y, depth).
"""
from pathlib import Path
import argparse, csv, hashlib, json
import cv2
import numpy as np
import tifffile

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def array(path):
    return np.load(path, mmap_mode='r', allow_pickle=False)

def layout(folder, split, segment):
    items = json.loads((folder / 'segments.json').read_text(encoding='utf-8'))[split]
    item, = [v for v in items if v['id'] == segment]
    sl = slice(item['patch_start'], item['patch_end'])
    boxes = np.asarray(array(folder / (split + '_xyxys.npy'))[sl])
    src = array(folder / (split + '_images.npy'))[sl]
    if not (0 <= sl.start < sl.stop <= len(array(folder / (split + '_images.npy')))) or len(src)!=sl.stop-sl.start:
        raise ValueError('Segment slice outside pack')
    if item.get('reverse_layers'):
        raise ValueError('This loader expects a fragment with reverse_layers=false')
    data, support = materialize(src, boxes, tuple(item['canvas_shape']))
    return data, support, boxes, sl

def materialize(src, boxes, shape):
    if len(src) != len(boxes) or not len(src) or src.ndim != 4 or src.shape[3] != 24:
        raise ValueError('Need N aligned 24-deep patches and N boxes')
    if src.dtype != np.uint8 or len(shape) != 2 or boxes.shape[1:] != (4,) or boxes.dtype.kind not in 'ui':
        raise ValueError('Expected uint8 patch input and XYXY boxes')
    a = np.zeros((*shape,24), dtype=np.uint8)
    seen = np.zeros(shape, dtype=bool)
    for rect, patch in zip(boxes, src):
        x,y,x1,y1 = map(int,rect)
        if not (0 <= x < x1 <= shape[1] and 0 <= y < y1 <= shape[0] and
                (y1-y,x1-x) == tuple(src.shape[1:3])):
            raise ValueError(f'Invalid patch box {rect}')
        z = np.s_[y:y1,x:x1]
        if seen[z].any() and not np.array_equal(a[z][seen[z]], patch[seen[z]]):
            raise ValueError(f'Inconsistent values in overlap at {rect}')
        a[z] = patch
        seen[z] = True
    return a,seen

def surface_shape(dirs):
    def find(i):
        files = [Path(p)/f'{i:02d}.tif' for p in dirs]
        found = [p for p in files if p.is_file()]
        if not found:
            raise FileNotFoundError(files[0])
        if len(found)>1 and len({digest(t) for t in found}) != 1:
            raise ValueError(f'Ambiguous depth {i}')
        return found[0]
    paths = [find(i) for i in range(65)]
    with tifffile.TiffFile(paths[0]) as src:
        shape = src.pages[0].shape
    if len(shape) != 2:
        raise ValueError('Each file must be a single 2D grayscale image')
    return shape, paths

def reference(dirs,shape,step=2.37,center=32.,clip=200):
    full, paths = surface_shape(dirs)
    ratios = np.array(full)/np.array(shape)
    if abs(ratios[0]/ratios[1]-1.) > .005:
        raise ValueError('Aspect ratio mismatch. Supply a coextensive registered surface')
    grid = center+(np.arange(24)-12)*step
    if step<=0 or not np.all(np.isfinite(grid)) or grid.min()<0 or grid.max()>=64:
        raise ValueError('Depth grid would extrapolate')
    def plane(i):
        p = paths[i]
        with tifffile.TiffFile(p) as tif:
            if len(tif.pages) != 1:
                raise ValueError(f'Expected one layer in {p}')
            a = tif.asarray()
        if a.shape != full or a.dtype.kind != 'u' or a.dtype.itemsize != 2:
            raise ValueError(f'Unexpected shape or type at {p}')
        a = a.astype(np.uint16,copy=False)
        return cv2.resize(a,shape[::-1],interpolation=cv2.INTER_AREA).astype(np.float32)
    result = np.empty((*shape,24),np.uint8)
    for i,t in enumerate(grid):
        j = int(np.floor(t))
        mix = t-j
        values = plane(j)*(1-mix)+plane(j+1)*mix
        result[:,:,i] = np.floor(values/256).clip(0,clip).astype(np.uint8)
    return result

def texture(a):
    t = np.asarray(a,dtype=np.float32)
    return t-cv2.GaussianBlur(t,(9,9),1.8)

def correlation(x,y):
    # NCC of signed high-pass detail. Avoid reducing an individual sample to a one-pixel decision.
    denominator = np.sqrt(np.sum(x*x,dtype=np.float64)*np.sum(y*y,dtype=np.float64))
    return float(np.sum(x*y,dtype=np.float64)/denominator) if denominator>1e-10 else 0.

def locations(valid,radius,half,max_sites,seed):
    h,w = valid.shape
    # Non-overlapping reference search regions, randomized site order but no selection by intensity.
    border = radius+half+6
    step = 2*border+2
    eroded = cv2.erode(valid.astype(np.uint8),np.ones((2*half+11,)*2,np.uint8),borderType=cv2.BORDER_CONSTANT)
    pos = [(r,c) for r in range(border,h-border+1,step)
                 for c in range(border,w-border+1,step) if eroded[r,c]]
    if len(pos)<8:
        raise ValueError(f'Only {len(pos)} usable disjoint sites. Reduce radius or use a larger field')
    return np.random.default_rng(seed).permutation(np.array(pos,dtype=int))[:max_sites]

def slices(a,r,c,m):
    return a[r-m:r+m,c-m:c+m]

def search(query,ref,radius):
    # Four sparse planes, even and odd depths, matched jointly. Multiple local solutions can indicate nonrigid offsets.
    z = np.array([8,10,13,15])
    best = None
    for rev in (False,True):
        anchor = np.ascontiguousarray(query[:,:,23-z if rev else z])
        for shift in range(-8,9):
            volume = np.ascontiguousarray(ref[:,:,z+shift])
            match = cv2.matchTemplate(volume,anchor,cv2.TM_CCORR_NORMED)
            _,peak,_,(x,y) = cv2.minMaxLoc(match)
            if best is None or peak>best[0]:
                best = (float(peak),int(x-radius),int(y-radius),shift,rev)
    return best

def fixed(query,ref,radius,choice):
    dx,dy,dz,rev = choice
    n = len(query)
    z = np.array([8,10,13,15])
    a = query[:,:,23-z if rev else z]
    b = ref[radius+dy:radius+dy+n,radius+dx:radius+dx+n,z+dz]
    return correlation(a,b)

def estimate(rows):
    # The upper half is less susceptible to flat matches. No registration is applied automatically.
    strong = sorted(rows,key=lambda a:a[0],reverse=True)[:max(1,len(rows)//2)]
    rev = np.mean([r[-1] for r in strong])>.5
    use = [r[1:4] for r in strong if r[4]==rev]
    return tuple(int(q) for q in np.rint(np.median(use,axis=0)))+(bool(rev),)

def audit(patches,trusted,valid,radius=36,half=18,max_sites=192,seed=9617):
    if patches.shape!=trusted.shape or valid.shape!=patches.shape[:2] or patches.shape[2:]!=(24,):
        raise ValueError('Incompatible canvases')
    if radius<1 or half<3 or max_sites<8:
        raise ValueError('Search geometry is too small')
    pts = locations(valid,radius,half,max_sites,seed)
    def inputs(r,c):
        q = texture(slices(patches,r,c,half+5))[5:-5,5:-5]
        v = texture(slices(trusted,r,c,half+radius+5))[5:-5,5:-5]
        return q,v
    fit = [search(*inputs(r,c),radius) for r,c in pts[::2]]
    if max(row[0] for row in fit)<=0:
        raise ValueError('No informative CT texture in calibration sites')
    dx,dy,dz,rev = estimate(fit)
    results = []
    for i,(r,c) in enumerate(pts):
        q,v = inputs(r,c)
        peak,x,y,z,flip = fit[i//2] if i%2==0 else search(q,v,radius)
        base = fixed(q,v,radius,(0,0,0,False))
        matched = fixed(q,v,radius,(dx,dy,dz,rev))
        control = fixed(q,v,radius,(-radius if dx>=0 else radius,dy,dz,rev))
        results.append(dict(row=int(r),column=int(c),split='fit' if i%2==0 else 'test',
                       nominal=base,registered=matched,control=control,
                       local_peak=peak,local_dx=x,local_dy=y,local_dz=z,local_reverse=flip))
    held = results[1::2]
    summary = dict(fit_sites=len(fit),test_sites=len(held),radius=radius,seed=seed,
                   dx=dx,dy=dy,dz=dz,reverse=rev,
                   note='Patch to trusted coordinates. Report held-out fixed correlations separately from local search peaks.')
    for field in ('nominal','registered','control','local_peak'):
        t = [r[field] for r in held]
        summary[field+'_median'] = float(np.median(t))
        summary[field+'_mean'] = float(np.mean(t))
    return summary,results

def write_variant(path,trusted,boxes,folder,split,sl,standalone=False):
    # Preserve all unrelated patches and input files. Final output is published only on success.
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    src = array(folder/(split+'_images.npy'))
    count = len(boxes) if standalone else len(src)
    tmp = path.with_suffix(path.suffix+'.tmp')
    if tmp.exists() or tmp.is_symlink():
        raise FileExistsError(tmp)
    out = np.lib.format.open_memmap(tmp,mode='w+',dtype='u1',shape=(count,*src.shape[1:]))
    if not standalone:
        for i in range(0,len(src),128):
            out[i:i+128] = src[i:i+128]
    for j,(x,y,x1,y1) in enumerate(boxes):
        out[j if standalone else sl.start+j] = trusted[y:y1,x:x1,:]
    out.flush()
    del out
    tmp.replace(path)
    return digest(path)

def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--pack',type=Path,required=True)
    cli.add_argument('--source',type=Path,nargs='+',required=True)
    cli.add_argument('--segment',required=True)
    cli.add_argument('--split',choices=['train','val'],default='val')
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--step',type=float,default=2.37)
    cli.add_argument('--center',type=float,default=32.)
    cli.add_argument('--radius',type=int,default=36)
    cli.add_argument('--sites',type=int,default=192)
    cli.add_argument('--rebuild',choices=['segment','full'])
    cli.add_argument('--confirm-registered-source',action='store_true')
    args=cli.parse_args(argv)
    if args.rebuild and not args.confirm_registered_source:
        cli.error('Check source frame and canvas independently and pass --confirm-registered-source')
    cv2.setNumThreads(1)
    original,valid,boxes,sl = layout(args.pack,args.split,args.segment)
    trusted = reference(args.source,valid.shape,args.step,args.center)
    summary,rows = audit(original,trusted,valid,radius=args.radius,max_sites=args.sites)
    summary.update(segment=args.segment,split=args.split,depth_step=args.step,depth_center=args.center,
                   n=len(boxes),covered=int(valid.sum()),canvas=list(valid.shape))
    folder = args.output
    folder.mkdir(parents=True,exist_ok=True)
    if any((folder/f).exists() for f in ['sites.csv','summary.json']):
        raise FileExistsError('Choose a new output directory')
    if args.rebuild:
        name = args.segment+'_images.npy' if args.rebuild=='segment' else args.split+'_images.npy'
        if Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Invalid output file name')
        summary['variant_sha256'] = write_variant(folder/name,trusted,boxes,args.pack,args.split,sl,args.rebuild=='segment')
    with open(folder/'sites.csv','x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with open(folder/'summary.json','x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()