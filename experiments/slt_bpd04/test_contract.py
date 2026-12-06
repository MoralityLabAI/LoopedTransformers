import unittest,random
import torch
from .objective import weighted_ce,credit_loss,retention_kl,grads,mix_credit,norm,probe_updates
from .retention_gym import roster,batch,score,credit
from .native_trace import SCHEMA,MODEL,row_digest,replay_tokens
class Contract(unittest.TestCase):
    def test_antisymmetric_credit(self):
        torch.manual_seed(41);z=torch.nn.Parameter(torch.randn(2,7,11));y=torch.arange(7).expand(2,7);m=torch.ones_like(y,dtype=torch.bool)
        p=torch.tensor([[1,3],[1,3]]);d=torch.tensor([.5,-.25]);U=weighted_ce(z,y,m);C=credit_loss(z,y,m,p,d)
        w=torch.ones_like(y,dtype=torch.float32);w[:,1]+=d;w[:,3]-=d
        torch.testing.assert_close(weighted_ce(z,y,m,w),U+C)
        torch.testing.assert_close(weighted_ce(z,y,m,2-w),U-C)
        gu=grads(U,[z],retain_graph=True);gc=grads(C,[z])
        plus,r=mix_credit(gu,gc,gamma=.3,cap=1000.)
        self.assertAlmostEqual(r["achieved_ratio"],.3,places=6)
        minus,_=mix_credit(gu,gc,sign=-1,gamma=.3,cap=1000.)
        torch.testing.assert_close((plus[0]+minus[0])/2,gu[0])
    def test_kl_root_weight(self):
        base=torch.tensor([[[1.,2.],[1.,2.]],[[2.,1.],[2.,1.]]]);m=torch.tensor([[True,False],[True,True]])
        v,r=retention_kl(base,base,m,root_index=torch.tensor([0,1]))
        self.assertEqual(float(v),0.);self.assertEqual(r.tolist(),[0.,0.])
        q=base.flip(-1).requires_grad_(True);v,_=retention_kl(q,base,m)
        self.assertGreater(float(v),0.);self.assertTrue(torch.isfinite(grads(v,[q])[0]).all())
    def test_rollback_and_rng(self):
        p=torch.nn.Parameter(torch.tensor([1.,2.]));old=p.detach().clone();r0=torch.get_rng_state().clone();py=random.getstate()
        def judge():
            torch.rand(2);random.random()
            return {"value":float(p.sum())}
        r=probe_updates([p],[torch.ones_like(p)],.5,judge,lambda _:False,commit=True)
        self.assertEqual(r["status"],"rejected");self.assertTrue(torch.equal(p,old));self.assertTrue(torch.equal(torch.get_rng_state(),r0));self.assertEqual(random.getstate(),py)
        with self.assertRaises(RuntimeError):
            probe_updates([p],[torch.ones_like(p)],.5,lambda:(_ for _ in ()).throw(RuntimeError("failed trial")),lambda _:True)
        self.assertTrue(torch.equal(p,old))
        r=probe_updates([p],[torch.ones_like(p)],.5,judge,lambda _:True,commit=True)
        self.assertAlmostEqual(r["delivered_norm"],.5,places=6)
    def test_constructed_base_and_credit(self):
        b=batch(roster(919,4,4,7,set()));self.assertEqual(score(b)["accuracy"],1.)
        d,r=credit(b);self.assertEqual(r["stage_effects"],[0.,1.]);self.assertTrue((d==-.5).all())
    def test_raw_replay_only_observed_tokens(self):
        r={"schema":SCHEMA,"model":MODEL,"source_checkpoint":None,"split":"train","prompt_ids":[10,11],"completion_ids":[12,13,14],"cap":8,"completion_tokens":3,"prompt_tokens":2,"verified":True,"stop_reason":"stop","admitted":True}
        r["sha256"]=row_digest(r);self.assertEqual(replay_tokens(r),([10,11,12,13,14],[0.,0.,1.,1.,1.]))
        r["split"]="dev";r["sha256"]=row_digest(r)
        with self.assertRaises(ValueError):replay_tokens(r)
if __name__=="__main__":unittest.main()
