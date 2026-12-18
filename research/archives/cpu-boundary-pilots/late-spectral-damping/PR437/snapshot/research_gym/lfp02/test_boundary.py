import types
import unittest
from types import SimpleNamespace
import numpy as np
import torch
from boundary import Boundary, Mode, fit_mode, patch_forward


def wrapper(model, depth):
    cfg = SimpleNamespace(num_passes=depth)
    def custom_forward(self, input_ids=None, attention_mask=None, past_key_values=None, use_cache=None):
        h = input_ids
        blocks = h.new_zeros(*h.shape[:-1],0,h.shape[-1])
        start_l,end_l,n_layers = 0,2,3
        pre_h,pre_b = h,blocks
        n_pre = pre_b.shape[-2]
        for lidx in range(start_l, end_l):
            blocks = torch.cat((blocks,h.unsqueeze(-2)),dim=-2)
            h = -1.2*h if lidx==0 else h
        for _loop_idx in range(1, cfg.num_passes):
            prev_b = blocks[..., n_pre + 1 :, :]
            prev_h = h
            h,blocks = pre_h,pre_b
            for lidx in range(start_l,end_l):
                blocks = torch.cat((blocks,h.unsqueeze(-2)),dim=-2)
                h = -1.2*prev_h if lidx==0 else h
        for lidx in range(end_l, n_layers):
            h = h + blocks[..., -1, :]
        return h
    return types.MethodType(custom_forward,model)


class TestBoundary(unittest.TestCase):
    def test_noop_and_r3_prefix(self):
        h=torch.tensor([[[1.,2.],[3.,4.]]])
        mode=Mode([1,0,1,0],[.5,0,.5,0],-1.2)
        for depth in (1,3,4,6):
            native=wrapper(SimpleNamespace(),depth)
            base=Boundary(capture_full=True)
            self.assertTrue(torch.equal(native(h,use_cache=False),patch_forward(native,base,depth)(h,use_cache=False)))
            active=Boundary(mode,capture_full=True)
            out=patch_forward(native,active,depth)(h,use_cache=False)
            for a,b in zip(base.raw_prefix,active.raw_prefix):
                self.assertTrue(torch.equal(a,b))
            if depth<=3:
                self.assertTrue(torch.equal(out,native(h,use_cache=False)))
            else:
                self.assertFalse(torch.equal(out,native(h,use_cache=False)))
            self.assertEqual(active.realized_rms[:min(depth,3)],[0.]*min(depth,3))
            self.assertIsNone(active.previous)

    def test_cache_and_padding_fail_closed(self):
        h=torch.ones(1,2,2)
        p=patch_forward(wrapper(SimpleNamespace(),4),Boundary(),4)
        for kwargs in ({},{'use_cache':True},{'use_cache':False,'past_key_values':object()},{'use_cache':False,'attention_mask':torch.tensor([[1,0]])}):
            with self.assertRaises(RuntimeError):
                p(h,**kwargs)

    def test_dtype_and_fixed_point(self):
        mode=Mode([1,0],[1,0],-1.2)
        a=torch.tensor([[[1,2]]],dtype=torch.bfloat16)
        self.assertTrue(torch.equal(mode.apply(a,a),a))
        self.assertEqual(mode.apply(a,-a).dtype,a.dtype)

    def test_fit_and_heldout_guard(self):
        def traces(seed):
            rng=np.random.default_rng(seed)
            out=[]
            for _ in range(6):
                q=rng.normal(size=(5,3)); h=q+rng.normal(size=(5,3)); s=[h]
                for _ in range(5):
                    h=q+(h-q)*[-1.24,.72,.5]; s.append(h)
                out.append(np.stack(s))
            return out
        mode,info=fit_mode(traces(1),traces(2),rank=3)
        self.assertAlmostEqual(mode.eigenvalue,-1.24)
        self.assertLess(info['diagnostic_relative_residual'],1e-10)
        with self.assertRaises(RuntimeError):
            fit_mode(traces(1),[np.random.default_rng(3).normal(size=(6,5,3))],rank=3)

    def test_layout_and_nonfinite_guard(self):
        c=Boundary()
        h=torch.ones(1,2,2); b=h.unsqueeze(-2)
        c.visit(b,h,0,1)
        with self.assertRaises(RuntimeError):
            c.visit(b+1,h,0,2)
        c.reset()
        with self.assertRaises(RuntimeError):
            c.visit(b,h*float('nan'),0,1)


if __name__=='__main__': unittest.main()
