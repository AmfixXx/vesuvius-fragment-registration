"""Paired CT surface sampling. Geometry is XYZ on disk, ZYX internally.
Implements integer UV and signed depth as observed in the July 2024 render convention.
Only NumPy is required by this module.
"""
import numpy as np
from pathlib import Path
import json
import re

def check_source(meta, shape_zyx, expected_energy, expected_id=None, voxel_size=3.24):
    """Fail closed on mismatched shape, UUID, voxel size or energy."""
    rec=json.loads(Path(meta).read_bytes()) if isinstance(meta,(str,Path)) else meta
    dims=tuple(int(rec[k]) for k in ('slices','height','width'))
    if tuple(shape_zyx)!=dims:
        raise ValueError(f'Raw grid {shape_zyx} does not match acquisition {dims}')
    if expected_id is not None and str(expected_id)!=str(rec['uuid']):
        raise ValueError('Different volume UUID')
    energy=re.findall(r'(?<![.\d])(\d+(?:\.\d+)?)\s*keV\b',rec['name'],re.I)
    if len(energy)!=1 or not np.isclose(float(energy[0]),expected_energy):
        raise ValueError('Energy in acquisition metadata differs from surface reference')
    if not np.isclose(float(rec['voxelsize']),voxel_size):
        raise ValueError('Unexpected voxel size')
    return rec

def read_ppm(file):
    """Memory map little-endian Volume Cartographer double-precision per-pixel map."""
    path=Path(file)
    h={}
    with path.open('rb') as f:
        for i in range(32):
            line=f.readline(2048).decode('ascii').strip()
            if line=='<>':
                end=f.tell()
                break
            key,sep,value=line.partition(':')
            if not sep:
                raise ValueError('Invalid PPM header')
            h[key.strip()]=value.strip()
        else:
            raise ValueError('No PPM terminator')
    if h.get('type')!='double' or int(h['dim'])!=6 or h.get('ordered')!='true':
        raise ValueError('Expected ordered 6-tuples of doubles')
    shape=(int(h['height']),int(h['width']),6)
    if min(shape[:2])<2 or path.stat().st_size!=end+shape[0]*shape[1]*48:
        raise ValueError('Incorrect PPM length')
    return np.memmap(path,mode='r',dtype='<f8',offset=end,shape=shape)

def surface_points(ppm,y,x,factor,mode='integer'):
    """UV origin is pixel zero. Output p and n use Z,Y,X in source voxels."""
    v=np.asarray(y,dtype='d')*factor
    u=np.asarray(x,dtype='d')*factor
    i=v.astype(np.int64)
    j=u.astype(np.int64)
    if (i<0).any() or (j<0).any() or (i>=ppm.shape[0]).any() or (j>=ppm.shape[1]).any():
        raise ValueError('UV is out of range')
    s=ppm[i,j]
    if mode=='bilinear':
        i2=np.minimum(i+1,ppm.shape[0]-1)
        j2=np.minimum(j+1,ppm.shape[1]-1)
        f=(u-j)[...,None]
        g=(v-i)[...,None]
        b=ppm[i,j2];c=ppm[i2,j];d=ppm[i2,j2]
        s=s*(1-f)*(1-g)+b*f*(1-g)+c*(1-f)*g+d*f*g
    elif mode!='integer':
        raise ValueError('Choose integer or bilinear')
    good=np.isfinite(s).all(-1)&(s[...,:3]!=0).any(-1)&(i>0)&(j>0)
    return s[...,2::-1],s[...,5:2:-1],good

def offsets(layers, factor, center=32, mode='integer'):
    raw=(np.asarray(layers,dtype='d')-center)*factor
    if mode=='integer':return np.trunc(raw)
    if mode=='continuous':return raw
    raise ValueError('Choose integer or continuous depth')

def project(p,n,layers,factor,mode='integer',center=32):
    return p[...,None,:]+offsets(layers,factor,center,mode)[...,None]*n[...,None,:]

def interpolate(volume,xyz,origin=(0,0,0),precision='high_byte'):
    """Trilinear sampling in XYZ order. Array coordinates, xyz and origin are all ZYX.
    Return intensities and the explicit mask of supported samples. Never wrap voxels.
    """
    if volume.dtype.kind!='u' or volume.dtype.itemsize!=2 or len(volume.shape)!=3:
        raise ValueError('A 3-D unsigned 16-bit CT is required')
    if min(volume.shape)<2:
        raise ValueError('Volume is too small')
    q=np.asarray(xyz,dtype='d')-np.asarray(origin,dtype='d')
    valid=((q>=0)&(q<np.asarray(volume.shape)-1)).all(-1)
    q[~valid]=0.
    idx=q.astype(np.int32)
    rz,ry,rx=np.moveaxis(q-idx,-1,0)
    z,y,x=np.moveaxis(idx,-1,0)
    if precision not in ('high_byte','full'):
        raise ValueError('Choose high_byte or full')
    def edge(c,a):
        values=volume[z+c,y+a,x]
        after=volume[z+c,y+a,x+1]
        if precision=='high_byte':
            values=values>>8
            after=after>>8
        return values*(1-rx)+after*rx
    def plane(c):
        return edge(c,0)*(1-ry)+edge(c,1)*ry
    data=plane(0)*(1-rz)+plane(1)*rz
    if precision=='full':data/=256.
    return np.where(valid,data,0).astype('u1'),valid
