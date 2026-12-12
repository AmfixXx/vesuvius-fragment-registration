"""Small public-data check for the provenance of one Frag3 validation patch.

With --fetch this makes HTTPS GET requests for about 33 MB in total. The two
large inputs are read using byte ranges. Responses are verified in memory.
No training data, annotations, models, local configuration or uploads.
"""
import argparse
import hashlib
import io
import json
from urllib.request import Request, urlopen

import cv2
import numpy as np
from numcodecs import Blosc

from render_fragment import FACTOR, LAYERS
from sampling import check_source, interpolate, project

SOURCE = 'https://dl.ash2txt.org/fragments/Frag3/PHercParis1Fr34.volpkg/'
PNG = 'https://dl.ash2txt.org/community-uploads/jrudolph/rescaled-fragments/train_scrolls/Frag3/'
PACK = ('https://huggingface.co/datasets/YoussefMoNader/ink-8um-v8-patchpack/'
        'resolve/d67b1c1548ef93df9e00e804870f89127817f4c5/')
PPM = SOURCE + 'working/54keV_exposed_surface/result.ppm'
IMAGES = PACK + 'val_images.npy'
PATCH = 33613
SHAPE = (43249, 64, 64, 24)
CHUNK = (31, 5, 37)
ACQUISITIONS = {54: '20230215142309', 88: '20230212182547'}
# Byte counts and SHA-256 values from a separate local, full-input comparison.
PINS = {
    'volumes_zarr/54keV_3.24um_.zarr/0/.zarray':
        (401, '7ae31aafc8799780600cd388189733bf9345e0d8323ba3c055e35e3732b96aaa'),
    'volumes_zarr/88keV_3.24um_.zarr/0/.zarray':
        (401, 'ebc6c88d421b91eeac069b0b5f10a8ccce4788cbef11d63b11dc32b56c144561'),
    'segments.json':
        (4233, '4675eb308650d682b33de0319c1af8c4790a0eacd9dfdf973818ec23db479943'),
    'val_xyxys.npy':
        (692112, '6ca76194f9ab587ed4e1f437b9c38247c66fac60d5c4b5a0c6266e860c506357'),
    'volumes/20230212182547/meta.json':
        (188, '29048c05583cdc6e3adbfcb71dd891bfa2ce48b3e1b68f054140d947c5fced4e'),
    'volumes/20230215142309/meta.json':
        (198, '812ed4d7710b98a8a28ca377de31f8a6974c8996adbdca134160969ec51cfb0c'),
    'layers/20.png':
        (3611936, '77a6f61ef2dfd003794beea261e79184bf3b7246f5cd9cc8b4b33f3ce0ee6814'),
    'layers/32.png':
        (3097925, 'bb805ca26fccd872923d2974d10122badfd5aaac72b6e8c5b8066f2aa237da01'),
    'layers/43.png':
        (2834439, '05a8714f6c86e2cdd870f97b91e77b209c7dd3215df16581870217cfc799f589'),
    'volumes_zarr/54keV_3.24um_.zarr/0/31/5/37':
        (4075191, '795a60ce7db3ca2c37c479ed864b3bcbd425b7c1c743cf43eecbe34a1679c574'),
    'volumes_zarr/88keV_3.24um_.zarr/0/31/5/37':
        (4017888, '5b6f199316f5bd89fcbcd0a559b1b394d4720ca29e70eec5dd79a241fa9ec389'),
    'ppm_header':
        (73, '19c69de3cae5d11defe5e3ca1d4edb01fe50c2adb18400ac29a59a159a3370ff'),
    'npy_header':
        (128, '46e7780448ec3fb4118873396720d39c0c824bf2e28c1efda0ab2eb43663cb51'),
    'ppm_field':
        (14364000, '7807c544c7a3a09a62476fa13535c0c17b6001c4fd9af88575f0df9ff16e6e31'),
    'npy_patch':
        (98304, 'fac431567dd570de1646d5682e7ab40f5910817ff5746c76020ec15265d76c55'),
}


def read_part(response, pin, byte_range=None):
    size, expected = PINS[pin]
    if byte_range is None:
        if response.status != 200:
            raise ValueError(f'Expected a full response for {pin}')
    else:
        low, high, total = byte_range
        wanted = f'bytes {low}-{high}/{total}'
        if response.status != 206 or response.headers.get('Content-Range') != wanted:
            raise ValueError(f'Exact byte range unavailable for {pin}')
        if high-low+1 != size:
            raise ValueError(f'Wrong byte count requested for {pin}')
    data = response.read(size+1)
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Unexpected length or digest for {pin}')
    return data


def fetch(pin, url, byte_range=None):
    headers = {'Accept-Encoding': 'identity'}
    if byte_range is not None:
        lo, hi, _ = byte_range
        headers['Range'] = f'bytes={lo}-{hi}'
    with urlopen(Request(url, headers=headers), timeout=45) as response:
        return read_part(response, pin, byte_range)


def get_patch(get):
    records = json.loads(get('segments.json', PACK+'segments.json'))['val']
    segment, = [r for r in records if r['id'] == 'Frag3']
    if (not segment['patch_start'] <= PATCH < segment['patch_end']
            or segment.get('reverse_layers') or segment['canvas_shape'] != [3115, 2150]):
        raise ValueError('Unexpected pack split')
    boxes = np.load(io.BytesIO(get('val_xyxys.npy', PACK+'val_xyxys.npy')), allow_pickle=False)
    if boxes.shape != (SHAPE[0], 4) or list(boxes[PATCH]) != [1600, 1056, 1664, 1120]:
        raise ValueError('Unexpected patch location')
    total = 128 + int(np.prod(SHAPE))
    buf = io.BytesIO(get('npy_header', IMAGES, (0, 127, total)))
    fmt = np.lib.format
    if fmt.read_magic(buf) != (1, 0):
        raise ValueError('Unexpected NumPy version')
    shape, fortran, dtype = fmt.read_array_header_1_0(buf)
    if shape != SHAPE or fortran or dtype != np.uint8 or buf.tell() != 128:
        raise ValueError('Unexpected input array header')
    stride = int(np.prod(SHAPE[1:]))
    start = 128 + PATCH*stride
    data = get('npy_patch', IMAGES, (start, start+stride-1, total))
    return np.frombuffer(data, 'u1').reshape(SHAPE[1:]), tuple(map(int, boxes[PATCH]))


def get_surface(get, box):
    x, y = box[:2]
    total = 73 + 7606*5249*48
    header = get('ppm_header', PPM, (0, 72, total))
    if not header.startswith(b'width: 5249\nheight: 7606\n') or not header.endswith(b'<>\n'):
        raise ValueError('Unexpected surface header')
    yy, xx = np.mgrid[y+20:y+44, x+20:x+44]
    idx = (yy*FACTOR).astype('i8')*5249 + (xx*FACTOR).astype('i8')
    start = 73 + int(idx.min())*48
    stop = 73 + (int(idx.max())+1)*48 - 1
    raw = get('ppm_field', PPM, (start, stop, total))
    field = np.frombuffer(raw, '<f8').reshape(-1, 6)[idx-idx.min()]
    if not np.isfinite(field).all() or (field[..., :3] == 0).all(-1).any():
        raise ValueError('Unsupported surface site')
    return field[..., 2::-1], field[..., 5:2:-1]


def get_block(get, energy):
    sid = ACQUISITIONS[energy]
    path = f'volumes/{sid}/meta.json'
    native = json.loads(get(path, SOURCE+path))
    prefix = f'volumes_zarr/{energy}keV_3.24um_.zarr/0/'
    path = prefix+'.zarray'
    source = json.loads(get(path, SOURCE+path))
    check_source(native, source['shape'], energy, sid)
    if (source['chunks'] != [128]*3 or source['compressor']['id'] != 'blosc'
            or source['order'] != 'C' or source['dtype'] != '<u2' or source.get('filters')):
        raise ValueError('Unexpected CT layout')
    path = prefix + '/'.join(map(str, CHUNK))
    raw = Blosc().decode(get(path, SOURCE+path))
    return np.frombuffer(raw, '<u2').reshape((128,)*3)


def compare(get):
    patch, box = get_patch(get)
    x, y, x1, y1 = box
    p, n = get_surface(get, box)
    coords = project(p, n, LAYERS, FACTOR)
    rounded = p[..., None, :] + np.rint((np.asarray(LAYERS)-32)*FACTOR)[:, None]*n[..., None, :]
    reference = patch[20:44, 20:44]
    sources = {}
    for layer in [20, 32, 43]:
        name = f'layers/{layer}.png'
        im = cv2.imdecode(np.frombuffer(get(name, PNG+name), 'u1'), cv2.IMREAD_UNCHANGED)
        if im is None or im.dtype != np.uint8 or im.shape != (3115, 2150):
            raise ValueError('Unexpected public layer')
        sources[layer] = im[y:y1, x:x1].copy()
    pack_errors = sum(int(np.count_nonzero(np.minimum(v, 200) != patch[..., j-20]))
                      for j, v in sources.items())
    report = dict(patch=PATCH, xyxy=box, pack_png_values=3*64*64,
                  pack_png_errors=pack_errors, ct_pack_values=reference.size,
                  ct_png_values=len(sources)*24*24, tests={})
    for energy in [54, 88]:
        a = get_block(get, energy)
        for kind, q in [('trunc', coords), ('round', rounded)]:
            v, ok = interpolate(a, q, np.array(CHUNK)*128)
            if kind == 'trunc' and not ok.all():
                raise ValueError('Sample outside the single CT block')
            diff = (np.minimum(v, 200) != reference) & ok
            png_diff = sum(int(np.count_nonzero((src[20:44, 20:44] != v[..., j-20]) & ok[..., j-20]))
                           for j, src in sources.items())
            report['tests'][f'{energy}_{kind}'] = dict(
                ct_pack_compared=int(ok.sum()), ct_pack_errors=int(diff.sum()),
                ct_png_compared=sum(int(ok[..., j-20].sum()) for j in sources),
                ct_png_errors=png_diff)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='Read pinned public data under their terms')
    if not parser.parse_args().fetch:
        parser.print_help()
        return
    result = compare(fetch)
    print(json.dumps(result, indent=2))
    if result['pack_png_errors'] or any(v for k, v in result['tests']['88_trunc'].items() if k.endswith('_errors')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
