"""Diagnostic replay for the 35 open Frag3 layers. Local, read-only data access.

This intentionally samples an 88 keV scan in a different acquisition's frame.
Do not use the replay, its boundary rules or its artifacts as a CT repair.
"""
import argparse
import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import tifffile

from ct_pair import digest, layout
from render_fragment import CT, FACTOR, PPM_SHA256, blocks, windows
from sampling import check_source, interpolate, project, read_ppm

ID = '20230212182547'
SHAPE = (6650, 1644, 6108)
LAYERS = tuple(range(15, 50))
IMAGE = (3115, 2150)
DAMAGED = 4119
DAMAGED_SHA256 = '49b05f04caa6fb9377db54642bf6afd9ae76d2f3a8eb76dd146c92a09dd60cda'


@lru_cache(maxsize=128)
def page(path, z):
    """Read the known 16-bit layout. Admit one damaged header only by exact hash."""
    if z == DAMAGED and digest(path) == DAMAGED_SHA256:
        return np.memmap(path, mode='r', offset=8, dtype='<u2', shape=SHAPE[1:]), 1024
    with tifffile.TiffFile(path) as f:
        first = f.pages[0]
        if (len(f.pages) != 1 or f.byteorder != '<' or first.shape != SHAPE[1:]
                or first.dtype != np.dtype('<u2') or not first.is_contiguous
                or first.dataoffsets != (8,) or first.databytecounts != (1644*6108*2,)):
            raise ValueError(f'Unexpected TIFF layout in {path}')
    return np.memmap(path, mode='r', offset=8, dtype='<u2', shape=SHAPE[1:]), SHAPE[1]


class Source(CT):
    """Fall back to trusted local reblocked arrays or original TIFF slices."""
    def __init__(self, roots, restored=None, tiffs=None):
        self.restored = restored
        self.tiffs = tiffs
        self.used = dict(zarr=set(), restored=set(), tiffs=set())
        super().__init__(roots)
        if tuple(self.shape) != SHAPE:
            raise ValueError('Wrong acquisition geometry')

    def _block(self, t):
        key = '/'.join(map(str, t))
        try:
            data = super()._block(t)
        except FileNotFoundError:
            if self.restored and (self.restored/(key + '.npy')).is_file():
                data = np.load(self.restored/(key + '.npy'), mmap_mode='r', allow_pickle=False)
                if data.shape != (128,)*3 or data.dtype.str != '<u2' or not data.flags.c_contiguous:
                    raise ValueError(f'Unexpected restored block {key}')
                self.used['restored'].add(t)
                return data
            if not self.tiffs:
                raise
            self.used['tiffs'].add(t)
            return self.native(t)
        self.used['zarr'].add(t)
        return data

    def native(self, t):
        z0, y0, x0 = np.array(t)*128
        z1, y1, x1 = np.minimum(self.shape, (np.array(t)+1)*128)
        data = np.zeros((128,)*3, dtype='<u2')
        for z in range(z0, z1):
            a, stop = page(self.tiffs/f'{z:04d}.tif', z)
            if y1 > stop:
                raise ValueError(f'Damaged page {z} outside checked rows')
            data[z-z0, :y1-y0, :x1-x0] = a[y0:y1, x0:x1]
        return data


def boundary(volume, q, lo, end, signed):
    """At the last complete block blend against zero. Only Z can be negative."""
    outside = ((q >= end).any(-1) | (q[..., 1:] < 0).any(-1))
    if not signed:
        outside |= q[..., 0] < 0
    q = np.where(outside[..., None], 0., q)
    frac, base = np.modf(q)
    dz, dy, dx = frac.T
    base = base.astype(np.int64)

    def get(iz, iy, ix):
        addr = np.maximum(base + (iz, iy, ix), 0)
        use = (addr < end).all(-1) & ~outside
        index = addr[use] - lo
        if np.any(index < 0) or np.any(index >= volume.shape):
            raise IndexError('Block does not cover replay address')
        out = np.zeros(len(q), dtype='d')
        out[use] = volume[tuple(index.T)] >> 8
        return out

    def plane(z):
        a = get(z, 0, 0)*(1-dx) + get(z, 0, 1)*dx
        b = get(z, 1, 0)*(1-dx) + get(z, 1, 1)*dx
        return a*(1-dy) + b*dy

    return np.clip(plane(0)*(1-dz) + plane(1)*dz, 0, 255).astype('u1')

def plan(source, surface, output):
    required = set()
    for *_, lo, hi in windows(surface, IMAGE, source.shape, LAYERS, side=32, replay_negative_z=True):
        required.update(blocks(lo, hi, source.chunk))
    output.mkdir(parents=True, exist_ok=True)
    with (output/'chunks.txt').open('x', encoding='utf-8') as f:
        for t in sorted(required):
            print('/'.join(map(str, t)), file=f)
    return dict(required_blocks=len(required))


def images(folder):
    data = np.empty((*IMAGE, len(LAYERS)), 'u1')
    for i, z in enumerate(LAYERS):
        path = folder/f'{z:02d}.png'
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None or img.dtype != np.uint8 or img.shape != IMAGE:
            raise ValueError(f'Expected a single-channel 8-bit image at {path}')
        data[..., i] = img
    return data


def sha(a):
    return hashlib.sha256(a.tobytes(order='C')).hexdigest()


def replay(source, surface, reference, covered=None):
    """Record three numerical rules on the same addresses without saving CT images."""
    out = np.zeros_like(reference)
    end = source.shape//64*64
    stats = {}
    if covered is not None:
        stats['patch_values'] = int(covered.sum())*24

    def add(key, value):
        stats[key] = stats.get(key, 0) + int(value)

    for y, x, p, n, lo, hi in windows(surface, IMAGE, source.shape, LAYERS, side=32, replay_negative_z=True):
        q = project(p, n, LAYERS, FACTOR)
        volume = source.roi(lo, hi)
        a, valid = interpolate(volume, q, lo)
        if not np.array_equal(valid, ((q >= 0) & (q < source.shape-1)).all(-1)):
            raise RuntimeError('Incomplete interpolation window')
        b = a.copy()
        c = a.copy()
        edge = ((q >= end-1) | (q < 0)).any(-1)
        if edge.any():
            b[edge] = boundary(volume, q[edge], lo, end, False)
            c[edge] = boundary(volume, q[edge], lo, end, True)
        out[y, x] = c
        target = reference[y, x]
        suspect = valid & (q[..., 0] >= DAMAGED-1) & (q[..., 0] < DAMAGED+1)
        clean = valid & ~suspect
        add('supported_excluding_4119', clean.sum())
        add('touching_4119', suspect.sum())
        if covered is not None:
            sel = covered[y, x, None] & ((np.asarray(LAYERS) >= 20) & (np.asarray(LAYERS) <= 43))
            add('patch_supported_excluding_4119', (sel & clean).sum())
            add('patch_touching_4119', (sel & suspect).sum())
        for tag, pred in [('native', a), ('complete_blocks', b), ('signed', c)]:
            err = pred != target
            # Processed positions replace initial zeros, including those on the PPM boundary.
            add(tag + '_delta', int(err.sum()) - int(np.count_nonzero(target)))
            add(tag + '_supported_errors', (err & valid).sum())
            add(tag + '_clean_errors', (err & clean).sum())
            if covered is not None:
                add(tag + '_patch_clean_errors', (sel & err & clean).sum())
    stats['values'] = reference.size
    stats['outside_or_background'] = reference.size - stats['supported_excluding_4119'] - stats['touching_4119']
    baseline = int(np.count_nonzero(reference))
    for tag in ['native', 'complete_blocks', 'signed']:
        stats[tag + '_errors'] = baseline + stats.pop(tag + '_delta')
    rows = []
    for i, z in enumerate(LAYERS):
        a = reference[..., i]
        b = out[..., i]
        rows.append(dict(layer=z, pixel_count=a.size, mismatches=int(np.count_nonzero(a != b)),
                         decoded_png_sha256=sha(a), diagnostic_replay_sha256=sha(b)))
    if sum(r['mismatches'] for r in rows) != stats['signed_errors']:
        raise RuntimeError('Mismatch accounting failed')
    stats['source_blocks'] = {key: len(v) for key, v in source.used.items()}
    return stats, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ppm', type=Path, required=True)
    parser.add_argument('--meta', type=Path, required=True, help='88 keV acquisition metadata')
    parser.add_argument('--zarr', nargs='+', type=Path, required=True, help='88 keV level-0 directories')
    parser.add_argument('--restored', type=Path, help='Optional local z/y/x.npy block tree')
    parser.add_argument('--tiffs', type=Path, help='Fallback directory of original 0000.tif etc.')
    parser.add_argument('--pack', type=Path, help='Optional original validation pack')
    parser.add_argument('--layers', type=Path, help='Public 15.png through 49.png')
    parser.add_argument('--plan', type=Path, help='List the required block keys and exit')
    parser.add_argument('--csv', type=Path, help='New file for aggregate replay checksums')
    args = parser.parse_args(argv)
    if not args.plan and not args.layers:
        parser.error('Specify --layers or --plan')
    source = Source(args.zarr, args.restored, args.tiffs)
    check_source(args.meta, source.shape, 88, ID)
    if digest(args.ppm) != PPM_SHA256:
        raise ValueError('Unexpected surface identity')
    surface = read_ppm(args.ppm)
    if tuple(int(s/FACTOR) for s in surface.shape[:2]) != IMAGE:
        raise ValueError('Unexpected chart dimensions')
    if args.plan:
        print(json.dumps(plan(source, surface, args.plan)))
        return
    if args.csv and args.csv.exists():
        raise FileExistsError(args.csv)
    covered = layout(args.pack, 'val', 'Frag3')[1] if args.pack else None
    if covered is not None and covered.shape != IMAGE:
        raise ValueError('Unexpected pack layout')
    stats, rows = replay(source, surface, images(args.layers), covered)
    with Path(__file__).with_name('replay.csv').open(encoding='utf-8') as f:
        pinned = list(csv.DictReader(f))
    stats['matches_pinned_table'] = pinned == [{k: str(v) for k, v in row.items()} for row in rows]
    if args.csv:
        with args.csv.open('x', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    print(json.dumps(stats, indent=2))
    if stats['signed_errors'] or not stats['matches_pinned_table']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
