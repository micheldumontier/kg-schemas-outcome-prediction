import unittest
import numpy as np
from inductive import make_fold


def fixture(value=100):
    names = [f'<http://nvasc.org/synth_patient_{i}>' for i in range(4)]
    names += [f'<http://nvasc.org/p{i}/x>' for i in range(4)]
    names += [f'"{v}"^^<http://nvasc.org/dt/age>' for v in (10,20,30,value)]
    names += ['<common>','<unseen>']
    rows = [(i,0,i+4) for i in range(4)]
    rows += [(i+4,1,i+8) for i in range(4)]
    rows += [(i+4,2,12 if i<3 else 13) for i in range(4)]
    return names,['edge','value','code'],np.asarray(rows),np.arange(4)


class InductiveTests(unittest.TestCase):
    def split(self, value=100):
        return make_fold(*fixture(value),[0,1],[2],[3],dim=4)

    def test_held_out_value_does_not_change_training_or_validation(self):
        a,b,c,_ = self.split()
        d,e,f,_ = self.split(10000)
        for lhs,rhs in [(a,d),(b,e)]:
            for field in ('x','numeric','edge_index','edge_type','patients'):
                np.testing.assert_array_equal(getattr(lhs,field),getattr(rhs,field))
        self.assertNotEqual(c.numeric.max(),f.numeric.max())
        self.assertAlmostEqual(c.numeric.max(),17.0)

    def test_training_vocabulary_and_unknown_shared_node(self):
        a,b,c,nr = self.split()
        self.assertEqual(nr,3)
        self.assertEqual(len(a.patients),2)
        self.assertEqual(len(b.patients),1)
        self.assertEqual(len(c.patients),1)
        self.assertTrue(np.any(a.x))
        self.assertTrue(np.any(b.x))
        self.assertFalse(np.any(c.x))

    def test_cross_patient_edges_rejected(self):
        n,r,t,p = fixture()
        with self.assertRaises(ValueError):
            make_fold(n,r,np.vstack((t,[0,0,7])),p,[0,1],[2],[3])

    def test_shared_message_targets_rejected(self):
        n,r,t,p = fixture()
        with self.assertRaises(ValueError):
            make_fold(n,r,np.vstack((t,[12,0,7])),p,[0,1],[2],[3])

    def test_unseen_relation_rejected(self):
        n,r,t,p = fixture()
        r.append('new')
        with self.assertRaises(ValueError):
            make_fold(n,r,np.vstack((t,[7,3,13])),p,[0,1],[2],[3])
