"""Small synthetic tests. No network, external data or GPU required."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
import tifffile
from numcodecs import Blosc

import ct_pair as cp
import sampling as sp
from render_fragment import CT, render, blocks

class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.rng=np.random.default_rng(108)
    def tearDown(self):
        self.temp.cleanup()

    def test_acquisition(self):
        a=dict(name='Example 54keV scan',width=48,height=70,slices=54,uuid='test',voxelsize=3.24)
        sp.check_source(a,(54,70,48),54,'test')
        for args in [((54,70,48),88,'test'),((48,70,54),54,'test'),((54,70,48),54,'other')]:
            with self.assertRaises(ValueError):sp.check_source(a,*args)
        with self.assertRaises(ValueError):sp.check_source(dict(a,voxelsize=3.2),(54,70,48),54)

    def test_geometry(self):
        p=np.zeros((20,30,6),'<f8')
        y,x=np.indices(p.shape[:2]);p[:,:,0]=x;p[:,:,1]=y;p[:,:,2]=37;p[:,:,5]=-1
        raw=self.root/'s.ppm'
        header=b'width: 30\nheight: 20\ndim: 6\nordered: true\ntype: double\nversion: 1\n<>\n'
        raw.write_bytes(header+p.tobytes())
        m=sp.read_ppm(raw)
        a,b,ok=sp.surface_points(m,[2,3],[5,4],7.91/3.24)
        np.testing.assert_array_equal(a,[[37,4,12],[37,7,9]])
        np.testing.assert_array_equal(b,[[ -1,0,0],[-1,0,0]])
        self.assertTrue(ok.all())
        np.testing.assert_array_equal(sp.offsets([20,30,31,32,33,34,43],7.91/3.24),[-29,-4,-2,0,2,4,26])
        np.testing.assert_array_equal(sp.project(a,b,[31,32,33],7.91/3.24)[0,:,0],[39,37,35])
        del m
        raw.write_bytes(header+p.tobytes()[:-1])
        with self.assertRaises(ValueError):sp.read_ppm(raw)

    def test_intensity(self):
        a=np.full((2,2,2),255,dtype='<u2')
        a[:,:,1]=2*256+255
        coords=np.array([[.4,.4,.3],[0,0,0],[-.1,0,0],[0,0,1.1]])
        v,m=sp.interpolate(a,coords)
        np.testing.assert_array_equal(m,[True,True,False,False])
        np.testing.assert_array_equal(v,[0,0,0,0])
        b,_=sp.interpolate(a,coords,precision='full')
        self.assertEqual(int(b[0]),1)

    def test_block_reader_and_support(self):
        m=dict(shape=[128,128,256],chunks=[128]*3,dimension_separator='/',order='C',
               dtype='<u2',zarr_format=2,compressor={'id':'blosc'})
        (self.root/'.zarray').write_text(json.dumps(m))
        folder=self.root/'0'/'0';folder.mkdir(parents=True)
        for t in (0,1):
            arr=np.full((128,128,128),256*(5+10*t),dtype='<u2')
            (folder/str(t)).write_bytes(Blosc().encode(arr))
        ct=CT([self.root])
        self.assertEqual(set(blocks([0,0,127],[1,1,129],128)),{(0,0,0),(0,0,1)})
        with self.assertRaises(FileNotFoundError):ct.block((0,0,2))
        surface=np.zeros((8,8,6))
        surface[1:,1:]=[127.5,35,10,0,0,1]
        a,n=render(ct,surface,(8,8),layers=[32,33],factor=1.)
        self.assertTrue((a[1:,1:]==10).all() and (n[1:,1:]==2).all())
        self.assertTrue((a[0]==0).all() and (n[:,0]==0).all())

    def test_disjoint_calibration(self):
        ref=self.rng.integers(1,201,(388,413,24),dtype=np.uint8)
        valid=np.ones(ref.shape[:2],dtype=bool)
        for reverse in [False,True]:
            q=np.roll(ref,(3,-7,-2),axis=(0,1,2))
            if reverse:q=q[:,:,::-1]
            s,rows=cp.audit(q,ref,valid,radius=10,half=12,max_sites=32)
            self.assertEqual([s[k] for k in ['dx','dy','dz','reverse']],[7,-3,2,reverse])
            self.assertGreater(s['registered_mean'],.999)
            self.assertLess(abs(s['control_mean']),.04)
            self.assertEqual(s['fit_sites'],16)
            for i,a in enumerate(rows):
                for b in rows[:i]:
                    self.assertGreater(max(abs(a['row']-b['row']),abs(a['column']-b['column'])),54)
        x=self.rng.integers(1,201,ref.shape,dtype=np.uint8)
        s,_=cp.audit(x,ref,valid,radius=10,half=12,max_sites=32)
        self.assertLess(abs(s['registered_mean']),.04)
        with self.assertRaises(ValueError):
            cp.audit(np.zeros_like(x),ref,valid,radius=10,half=12,max_sites=16)
        with self.assertRaises(ValueError):cp.audit(x,ref,~valid)

    def test_tiff_order_and_scaling(self):
        d=self.root
        for i in range(65):
            tifffile.imwrite(d/f'{i:02d}.tif',np.full((40,60),256*i,dtype='>u2'),byteorder='>')
        z=cp.reference([d],(20,30),step=2)
        np.testing.assert_array_equal(z[5,12],np.arange(8,56,2))
        with self.assertRaises(ValueError):cp.reference([d],(17,30))
        with self.assertRaises(ValueError):cp.reference([d],(20,30),step=5)

    def test_patch_layout_and_preservation(self):
        folder=self.root
        img=self.rng.integers(0,201,(12,18,24),dtype='u1')
        pairs=np.array([[0,0,12,12],[6,0,18,12]],dtype='i4')
        a=np.stack([img[:,:12],img[:,6:]])
        padded=np.concatenate([a,a])
        np.save(folder/'val_images.npy',padded)
        np.save(folder/'val_xyxys.npy',np.concatenate([pairs,pairs]))
        desc={'val':[dict(id='Frag3',patch_start=1,patch_end=3,canvas_shape=[12,18])]}
        (folder/'segments.json').write_text(json.dumps(desc))
        canvas,valid,boxes,sl=cp.layout(folder,'val','Frag3')
        np.testing.assert_array_equal(canvas,img)
        self.assertTrue(valid.all())
        a[0,0,7,1]^=1
        with self.assertRaises(ValueError):cp.materialize(a,pairs,(12,18))
        with self.assertRaises(ValueError):cp.materialize(a,pairs+1,(12,18))
        output=folder/'copy.npy'
        cp.write_variant(output,np.zeros_like(canvas),boxes,folder,'val',sl)
        out=np.load(output)
        np.testing.assert_array_equal(out[[0,3]],padded[[0,3]])
        self.assertFalse(out[1:3].any())
        np.testing.assert_array_equal(np.load(folder/'val_images.npy'),padded)
        with self.assertRaises(FileExistsError):cp.write_variant(output,canvas,boxes,folder,'val',sl)

    def test_fingerprint(self):
        from evidence import fingerprint
        import cv2
        a=self.rng.integers(0,256,(30,45,24),dtype='u1')
        for j in range(24):
            self.assertTrue(cv2.imwrite(str(self.root/f'{j+20}.png'),a[...,j]))
        valid=np.ones(a.shape[:2],dtype=bool)
        valid[0]=False
        b=np.minimum(a,200)
        b[0]=0
        r=fingerprint(self.root,b,valid)
        self.assertEqual(r['mismatch_clipped'],0)
        self.assertGreater(r['mismatch_raw'],0)
        self.assertEqual(r['layers_sha256'],r['pack_sha256'])
        b[5,5,20]^=1
        self.assertEqual(fingerprint(self.root,b,valid)['mismatch_clipped'],1)

    def test_short_paths(self):
        from evidence import bridge_test
        valid=np.ones((31,65),dtype=bool)
        ink=valid.copy()
        ink[:,27:31]=False
        f=bridge_test(ink,valid,ink)
        self.assertEqual(f['connected_paths'],0)
        self.assertGreater(f['short_paths'],1)
        g=bridge_test(ink,valid,valid)
        self.assertEqual(g['connected_paths'],g['short_paths'])

if __name__=='__main__':unittest.main()
