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

    def test_separated_graphs_give_the_joint_graph_outputs(self):
        # Inward-only messages: with equal inputs, a patient's output is the same in the joint and the split graph.
        import torch
        from torch_geometric.nn import RGCNConv
        names,_,triples,patients = fixture()
        splits = ([0,1],[2],[3])
        graphs = self.split()
        x,z = np.zeros((len(names),4),np.float32),np.zeros((len(names),1),np.float32)
        for g,ids in zip(graphs[:3],splits):
            rows = triples[np.isin(triples[:,0]%4,ids)]
            nodes = sorted(set(rows[:,[0,2]].ravel()),key=lambda i:names[i])
            x[nodes],z[nodes] = g.x,g.numeric
        torch.manual_seed(0)
        lin,convs = torch.nn.Linear(1,4),[RGCNConv(4,4,3,num_bases=2) for _ in range(3)]
        def run(x,z,edge,rel):
            h = lin(torch.as_tensor(z))+torch.as_tensor(x)
            for c in convs:
                h = torch.tanh(c(h,torch.as_tensor(edge),torch.as_tensor(rel)))
            return h.detach().numpy()
        order = sorted(range(3),key=lambda i:['edge','value','code'][i])
        rel = np.asarray([order.index(r) for r in triples[:,1]])
        joint = run(x,z,triples[:,[2,0]].T.copy(),rel)
        for g,ids in zip(graphs[:3],splits):
            out = run(g.x,g.numeric,g.edge_index,g.edge_type)
            np.testing.assert_allclose(out[g.patients],joint[patients[ids]],atol=1e-6)
