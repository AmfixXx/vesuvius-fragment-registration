"""Diagnostic-only replay tests. Synthetic sources and a deterministic local block."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from replay_frag3 import SHAPE, Source, boundary, sha
from render_fragment import windows
from sampling import interpolate, project


class BoundaryTests(unittest.TestCase):
    def test_interior_and_translation(self):
        rng = np.random.default_rng(81)
        volume = rng.integers(0, 65536, size=(9, 7, 8), dtype='<u2')
        start = np.array([26, 71, 60])
        points = rng.uniform([0, 0, 0], [7.99, 5.99, 6.99], size=(1000, 3)) + start
        expected, valid = interpolate(volume, points, start)
        self.assertTrue(valid.all())
        for signed in (False, True):
            got = boundary(volume, points, start, start+volume.shape, signed)
            np.testing.assert_array_equal(got, expected)

    def test_last_voxel_and_zero_extension(self):
        v = np.full((3,)*3, 128*256+250, dtype='<u2')
        q = np.array([[1.5, 1., 1.], [2., 1., 1.], [2.25, 1., 1.],
                      [2.5, 2.5, 2.5], [3., 1., 1.], [1., 4., 2.]])
        np.testing.assert_array_equal(boundary(v, q, np.zeros(3, int), (3,)*3, True),
                                      [128, 128, 96, 16, 0, 0])

    def test_signed_depth_and_independent_saturation(self):
        a = np.zeros((2,)*3, '<u2')
        a[0] = 80*256
        a[1] = 120*256
        pts = np.array([[-.25, 0., 0.], [-.875, .5, .5], [-1., .5, .5], [-1.25, .5, .5]])
        def run(signed=True):
            return boundary(a, pts, np.zeros(3, int), (2,)*3, signed)
        np.testing.assert_array_equal(run(False), [0, 0, 0, 0])
        np.testing.assert_array_equal(run(), [70, 45, 80, 80])
        a[1] = 255*256
        self.assertEqual(run()[1], 0)
        a[0] = 250*256
        a[1] = 0
        self.assertEqual(run()[1], 255)

    def test_window_fully_below_slice_zero(self):
        surface = np.zeros((4, 4, 6), 'd')
        surface[2, 1] = [1, 1, -10.25, 0, 0, 1]
        args = (surface, (4, 4), (6, 6, 6), (31, 32, 33), 1.)
        self.assertEqual(list(windows(*args)), [])
        [(y, x, p, n, lo, hi)] = list(windows(*args, replay_negative_z=True))
        np.testing.assert_array_equal([y[0], x[0]], [2, 1])
        np.testing.assert_array_equal([lo[0], hi[0]], [0, 2])
        q = project(p, n, args[3], 1.)[0]
        v = np.full(tuple(hi-lo), 19*256, dtype='<u2')
        np.testing.assert_array_equal(boundary(v, q, lo, args[2], True), [19, 19, 19])
        native, valid = interpolate(v, q, lo)
        self.assertFalse(valid.any() or native.any())

    def test_missing_block_is_an_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            meta = dict(zarr_format=2, order='C', dimension_separator='/', shape=SHAPE,
                        chunks=[128]*3, dtype='<u2', filters=None, compressor={'id': 'blosc'})
            (root/'.zarray').write_text(json.dumps(meta), encoding='utf-8')
            src = Source([root], restored=root)
            with self.assertRaises(FileNotFoundError):
                src.block((3, 4, 5))
            name = root/'3/4/5.npy'
            name.parent.mkdir(parents=True)
            np.save(name, np.zeros((128,)*3, 'u1'))
            with self.assertRaises(ValueError):
                src.block((3, 4, 5))
            np.save(name, np.full((128,)*3, 19, '<u2'))
            restored = src.block((3, 4, 5))
            self.assertEqual(restored[0, 0, 0], 19)
            self.assertEqual(src.used['restored'], {(3, 4, 5)})
            self.assertEqual(sha(restored), sha(restored.copy()))
            src.block.cache_clear()
            del restored


if __name__ == '__main__':
    unittest.main()
