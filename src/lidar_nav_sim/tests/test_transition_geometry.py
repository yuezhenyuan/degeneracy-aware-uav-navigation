#!/usr/bin/env python3
"""Physical geometry checks for the new independent transition scene."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/navigation'))
from transition_geometry import Geometry

class TransitionGeometry(unittest.TestCase):
    def test_layout_connectivity_and_clearance(self):
        for v in ['smooth','structured']:
            g=Geometry(v);c=g.validate()
            self.assertTrue(c['connected_with_body_plus_inflation']);self.assertTrue(all(c['open_joins'].values()))
            self.assertGreater(c['start_body_clearance_m'],.8);self.assertGreater(c['goal_body_clearance_m'],.8)
            self.assertEqual(g.columns,[[5.,0.,.35],[7.,-1.8,.35],[8.5,1.8,.35],[53.,0.,.4],[56.,1.5,.4],[59.,-1.5,.4]])
    def test_open_joins_and_no_axial_reference_in_middle(self):
        g=Geometry();dirs=np.array([[1.,0,0],[-1.,0,0]])
        hit,valid=g.cast(np.array([30.,0,1.2]),dirs)
        self.assertFalse(valid.any())
        full,_=g.cast(np.array([30.,0,1.2]),dirs,100.)
        np.testing.assert_allclose(full,[22.6,24.65])
        for x,d in [(9.,[1.,0,0]),(51.,[-1.,0,0])]:
            h,v=g.cast(np.array([x,0,1.2]),np.array([d]));self.assertFalse(v[0])
    def test_roof_is_physical_when_hidden(self):
        g=Geometry();h,v=g.cast(np.array([30.,0,1.2]),np.array([[0.,0,1.],[0,0,-1.],[0,1.,0],[0,-1.,0]]))
        np.testing.assert_allclose(h,[1.8,1.2,2.,2.]);self.assertTrue(v.all())
        self.assertFalse(any(k=='ceiling' for _,k in g.surfaces(roof=False)))
        self.assertTrue(any(k=='ceiling' for _,k in g.surfaces()))
    def test_structures_recess_outward_preserving_core(self):
        g=Geometry('structured');xx=np.linspace(10,50,200);p=np.c_[xx,np.full(len(xx),1.5),np.full(len(xx),1.2)]
        self.assertTrue((g.clearance(p,.33)>0).all())
        self.assertTrue(any(k=='groove_edge' for *_,k in g.rects))
        self.assertFalse(any(k=='groove_edge' for *_,k in Geometry().rects))
    def test_finite_surfaces_and_range(self):
        g=Geometry();rng=np.random.RandomState(7);d=rng.normal(size=(3000,3));d/=np.linalg.norm(d,axis=1)[:,None]
        h,v=g.cast(np.array([30.,0,1.2]),d,8.)
        self.assertTrue((h[v]<=8.).all());self.assertTrue((h[v]>=.3).all())
        full,_=g.cast(np.array([30.,0,1.2]),d,100.)
        self.assertTrue(np.isfinite(full).all())
        # Ray hits must lie on the very same reference/collision surfaces.
        p=np.array([30.,0,1.2])+h[v,None]*d[v]
        np.testing.assert_allclose(g.clearance(p),0.,atol=1e-10)
if __name__=='__main__':unittest.main()
