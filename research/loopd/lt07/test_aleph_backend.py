import tempfile
import unittest
from pathlib import Path
import torch
from safetensors.torch import save_file
from aleph_backend import Config,Aleph,Adapter,generate,crop,load_checkpoint,sha

class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42); torch.set_num_threads(1)
        self.cfg=Config(width=32,vocab=17,heads=4,kv=2,core_ff=64,context=64,blocks=4,core_start=1,core_end=3,shell_ff=48,reasoning=2)
        self.m=Aleph(self.cfg).eval().requires_grad_(False)

    def test_geometry(self):
        c=Config(); self.assertEqual(c.word,(0,*range(1,11),*range(1,11),11,12,13))
        with torch.device('meta'): m=Aleph(c,'meta')
        self.assertEqual(sum(t.numel() for t in m.parameters()),999352320)

    def test_suffix_and_rollback(self):
        for seed in range(12):
            rng=torch.Generator().manual_seed(seed); p=torch.randint(17,(7,),generator=rng).tolist(); s=torch.randint(17,(5,),generator=rng).tolist(); replacement=torch.randint(17,(3,),generator=rng).tolist()
            c=self.m.new_cache(64); self.m.advance(c,p); batch=self.m.advance(c,s)
            ref=self.m.reference(p+s)[-5:]; torch.testing.assert_close(batch,ref,atol=5e-5,rtol=5e-5)
            seq=self.m.new_cache(64); self.m.advance(seq,p); single=torch.cat([self.m.advance(seq,[t]) for t in s]); torch.testing.assert_close(batch,single,atol=5e-5,rtol=5e-5)
            for keep in (0,1,3,5):
                c=self.m.new_cache(64); self.m.advance(c,p+s); crop(c,len(p)+keep); got=self.m.advance(c,replacement)
                torch.testing.assert_close(got,self.m.reference(p+s[:keep]+replacement)[-3:],atol=5e-5,rtol=5e-5)

    def test_draft_and_eos(self):
        ad=Adapter(self.cfg,rank=4,visits=2).eval(); c=self.m.new_cache(64); self.m.advance(c,[1,2,3]); old=[(k[:,:,:3].clone(),v[:,:,:3].clone()) for k,v in c.pairs]
        q=self.m.shallow(c,4,5,ad); q.sum().backward(); self.assertTrue(ad.b.weight.grad.abs().sum()>0)
        for pair,ref in zip(c.pairs,old):
            for x,y in zip(pair,ref): self.assertTrue(torch.equal(x[:,:,:3],y))
        self.assertEqual(c.tokens,[1,2,3]); self.assertTrue(all(p.grad is None for p in self.m.parameters()))
        for seed in range(8):
            p=torch.randint(17,(6,),generator=torch.Generator().manual_seed(seed)).tolist(); greedy=generate(self.m,p,9)['tokens']
            for n,cap,eos in [(9,64,None),(0,64,None),(9,7,None),(9,64,greedy[0]),(9,64,greedy[3])]:
                ref=generate(self.m,p,n,eos=eos,cap=cap)['tokens']
                for mode,w in [('lookup',3),('lookup',5),('adapter',3),('adapter',5)]: self.assertEqual(generate(self.m,p,n,w,mode,ad,eos,cap,True)['tokens'],ref)

    def test_strict_load(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'tiny.safetensors'; save_file(self.m.state_dict(),str(p)); digest=sha(p)
            model=load_checkpoint(p,digest,cfg=self.cfg,device='cpu',precision='fp32')
            torch.testing.assert_close(model.reference([1,2,3]),self.m.reference([1,2,3]))
            with self.assertRaises(ValueError): load_checkpoint(p,'0'*64,cfg=self.cfg,device='cpu')

    def test_runner(self):
        from run_native import check_rosters,train,evaluate
        a=Adapter(self.cfg,rank=4,visits=2)
        rs={'train':[{'root':'t1','tokens':[1,2,3,4,5]},{'root':'t2','tokens':[3,5,7,9]}], 'development':[{'root':'d1','tokens':[1,4,9,2]},{'root':'d2','tokens':[2,8,4,9]}]}
        check_rosters(rs,self.cfg,40); self.assertEqual(len(train(self.m,rs['train'],a,4,40)),4)
        r=evaluate(self.m,rs['development'],a.eval(),40,8,None,2); self.assertNotEqual(r['verdict'],'PARITY_FAIL'); self.assertEqual(len(r['audits']),8); self.assertEqual(len(r['rows']),20)

if __name__=='__main__': unittest.main()
