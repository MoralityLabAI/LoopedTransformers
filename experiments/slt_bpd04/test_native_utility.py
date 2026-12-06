import unittest
import torch
from torch import nn
import torch.nn.functional as F
from .native_utility import Prefix,bind_dense,capture_reference,gradient_path_smoke,utility_trials
class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(11,6);self.shared=nn.Linear(6,6);self.head=nn.Linear(6,11)
    def forward(self,row):
        h=torch.zeros(1,6)
        for t in row.token_ids:h=torch.tanh(self.shared(h)+self.emb(torch.tensor([t])))
        return self.head(h)
class NativeUtilityContracts(unittest.TestCase):
    def test_streamed_native_interface_and_rollback(self):
        torch.set_num_threads(1);torch.manual_seed(57);m=Tiny()
        r=Prefix("smoke",(1,2,3,4),5);original=m(r).detach()
        a=bind_dense(m,m,"shared",rank=2,seed=9)
        torch.testing.assert_close(m(r),original,atol=0,rtol=0)
        smoke=gradient_path_smoke(m,a,r,minimum_visits=4);self.assertEqual(smoke["visits"],4)
        identity="a"*64;train=(Prefix("a",(1,3,2),5),Prefix("a",(1,3,2,5),2),Prefix("b",(2,3,4),6))
        cal=(Prefix("c",(4,3,5),1),Prefix("d",(6,2,1),8))
        rt=capture_reference(m,a,train,identity_sha256=identity);rc=capture_reference(m,a,cal,identity_sha256=identity)
        old=[p.detach().clone() for p in a.leaves()]
        def correct(r):return F.cross_entropy(m(r),torch.tensor([r.target]))
        def shuffled(r):return F.cross_entropy(m(r),torch.tensor([(r.target+1)%11]))
        def score():
            return {"accuracy":sum(int(m(r).argmax())==r.target for r in cal)/len(cal)}
        report=utility_trials(m,a,identity=identity,task_rows=train,retention_train=rt,
            auxiliaries={"forward":(train,correct),"shuffled":(train,shuffled)},calibration_tasks=cal,
            calibration_bank=rc,free_score=score,stop_ids=[10],radius=.05,limits={"mean_kl":.1,"worst_root_kl":.2,"early_stop_excess":.05,"retention_drop":0.},
            qualified_backward=True)
        self.assertEqual(len(report["arms"]),6)
        self.assertTrue(all(torch.equal(p,v) for p,v in zip(a.leaves(),old)))
        for k,v in report["arms"].items():
            if k in ("task_only","task_retention"):continue
            self.assertAlmostEqual(v["gradient_budget"]["achieved_ratio"],float(k.split("/")[-1]),places=6)
            self.assertEqual(len(v["finite_trials"]["trials"]),3)
            self.assertEqual(len(v["matched_radius_comparisons"]),3)
        with self.assertRaisesRegex(ValueError,"memory cap"):capture_reference(m,a,train,identity_sha256=identity,cap_bytes=4)
        self.assertTrue(a.enabled)
    def test_detached_path_rejected(self):
        m=Tiny();a=bind_dense(m,m,"shared",rank=2)
        with self.assertRaisesRegex(ValueError,"detached"):
            gradient_path_smoke(lambda r:m(r).detach(),a,Prefix("r",(1,2),3))
if __name__=="__main__":unittest.main()
