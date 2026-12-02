import itertools
import unittest
import numpy as np
from joint_codec import JointCodec,rank_order,unrank_order,metadata_fields,pack
from shape_rvq import train_rvq,encode_shapes,decode_shapes

class Tests(unittest.TestCase):
    def test_all_small_ordered_subsets(self):
        for d in range(1,7):
            for s in range(1,d+1):
                ranks=[]
                for order in itertools.permutations(range(d),s):
                    rank=rank_order(order,d);ranks.append(rank)
                    self.assertEqual(list(order),unrank_order(rank,d,s))
                self.assertEqual(ranks,list(range(len(ranks))))

    def test_code_only_decode_support_cash_and_tiny_weights(self):
        sel={1:{'stages':0,'transform':'identity'}};books={}
        for s in range(2,21):
            sel[s]={'stages':1,'transform':'identity'}
            cb=np.zeros((1,256,s));cb[0,1:]=1/s;books[s]=cb
        codec=JointCodec(sel,books)
        for k in [0,2,10,19]:
            w=np.zeros(k+1);w[-1]=1
            if k>0:w[0]=1e-20;w[-1]-=1e-20
            t=codec.encode(w);out=codec.decode(t,k)
            np.testing.assert_array_equal(w>0,out>0)
            self.assertAlmostEqual(out.sum(),1)
            self.assertTrue((out>=0).all())
        with self.assertRaises(ValueError):codec.decode([3,65535,1],2)
        with self.assertRaises(ValueError):codec.decode([1.0,0],2)
        with self.assertRaises(ValueError):codec.decode([1,0,1],2)

    def test_learned_roundtrip_save_contract(self):
        rng=np.random.default_rng(67);x=np.sort(rng.dirichlet([.5,.5,.5],512),axis=1)[:,::-1]
        cb,trace=train_rvq(x,np.ones(len(x)),entries=256,stages=2,iterations=3)
        self.assertGreater(sum(t['mean_updates'] for t in trace['stages_trace']),0)
        codec=JointCodec({3:{'stages':2,'transform':'identity'}},{3:cb})
        rows=[]
        for j,w in enumerate(x[:10]):
            a=np.zeros(6);a[[0,4,5]]=w
            rows.append({'weights':a.tolist(),'pool_size':5})
        tokens,pred=codec.roundtrip_many(rows)
        for r,t,w in zip(rows,tokens,pred):
            np.testing.assert_allclose(w,codec.decode(t,5),atol=1e-12)
            self.assertEqual(codec.encode(r['weights']),t)
            self.assertEqual(len(t),1+metadata_fields(6,3)+2)

if __name__=='__main__':unittest.main()
