"""No oracle actions or outcomes enter a policy. CPU FP32, two threads."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
import re
import tempfile
import time
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from lcgrt_v3.arm3c_twingold_v4 import data_dag as dag
from lcgrt_v3.arm3c_twingold_v4.models import (
    FlatDAGReasoner, LCGRTv4DAGReasoner, build_edge_tensors)
from lcgrt_v3.common import RMSNorm, MultiHeadAttn, SwiGLU
from study import OUT, corpora, digest, write

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
SEEDS = (17, 29)
DEPTHS = (1, 3, 6, 10)


def sanitize(d):
    """Only task signatures. Redact validation labels before building even one graph."""
    val = {t["module"] for t in d["tasks"] if t["split"] == "dev_val"}
    reject = val.copy()
    for m in sorted(d.get("modules", []), key=lambda x: x["dag_layer"]):
        if reject.intersection(m["local_imports"]):
            reject.add(m["module"])
    # Filter train sources as well as labels out of training IDF statistics.
    for rec in d["tasks"]:
        if rec["split"] == "dev_val":
            rec["ground_truth_tactics"] = ["skip"]
        for field in ("used_in_file_decls", "used_cross_module_decls"):
            rec.pop(field, None)
        code = d["module_sources"][rec["rel_path"]].splitlines()
        last = rec.get("inline_header_line", code[rec["prefix_end_line"] - 1])
        if not re.search(r":=\s*by\s*(?:--.*)?$", last):
            raise ValueError((rec["task_id"], last))
    d["tasks"] = [t for t in d["tasks"] if t["split"] == "dev_val" or t["module"] not in reject]
    return d


def graphs():
    # Strip theorem names from every query. Other declarations are indexed by the
    # parent code, limited to preceding lines and actual transitive imports.
    extract = dag._extract_theorem_header_and_binders

    def masked(prefix, name):
        match = list(re.finditer(r"(?m)^[^\n]*?\b(?:theorem|lemma)\s+(?:[\w']+\.)*"
                                 + re.escape(name) + r"[\w']*(?=\s|:|\(|\{|\[)", prefix))
        if not match:
            raise ValueError((name, prefix[-240:]))
        h = "theorem goal" + prefix[match[-1].end():]
        assert h.count(":= by") <= 1
        return extract(h, "goal")

    with tempfile.TemporaryDirectory(dir=OUT) as tmp, patch.object(
            dag, "_extract_theorem_header_and_binders", masked):
        paths = []
        for name, d in corpora():
            paths.append(os.path.join(tmp, name + ".json"))
            write(paths[-1], sanitize(d))
        ds = dag.build_arm3c_dataset(*paths, max_steps_per_thm=10)
    tr = ds["train_steps"]
    va = ds["val_steps"]
    assert len(va) == 254 and all(x.step_idx == 0 and x.gt_tactic == "skip" for x in va)
    assert not {x.module for x in tr}.intersection(x.module for x in va)
    return tr, va


class Additive(nn.Module):
    """Arm 4B matched-width pre-norm comparator."""
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.attn = MultiHeadAttn(d, 4)
        self.mlp = SwiGLU(d, mult=3.3333)

    def forward(self, x, mask):
        x = x + self.attn(self.n1(x), attn_mask=mask)
        return x + self.mlp(self.n2(x))


class Loop(LCGRTv4DAGReasoner):
    def __init__(self, arm):
        super().__init__(init_mode="identity")
        self.arm = arm
        if arm == "add":
            self.adapter = None
            self.core = Additive(self.d)
        elif arm == "dense":
            self.core.attn.type_bias = None
        self.cap()

    def cap(self):
        if self.adapter is not None:
            self.adapter.enforce_ws_cap(0.92)

    def forward(self, x, types, edges, K, memory="reset", shuffle=False):
        # The parent prelude already has a final RMSNorm.
        e = self.prelude(x, types)
        s = torch.zeros_like(e)
        mask = (types == 0)[:, None, None, :].float() * -1e4
        if self.arm == "soft":
            oh, _ = build_edge_tensors(edges)
            if shuffle:
                # Relabel node locations independently of features. Same multiset
                # of visible edge doses, no padding shuffled into real slots.
                order = torch.arange(e.size(1)).repeat(len(e), 1)
                for idx, row in enumerate(types):
                    ids = torch.where(row != 0)[0]
                    order[idx, ids] = ids.roll(1)
                b = torch.arange(len(e))[:, None, None]
                oh = oh[b, order[:, :, None], order[:, None, :]]
            mask = mask + (oh @ self.core.attn.type_bias).permute(0, 3, 1, 2)
        reg = None
        for r in range(K):
            anchor = e if reg is None else e + reg
            x = s + anchor if self.adapter is None else self.adapter(s, anchor)
            s = self.core(x, mask)
            if r == 0 and memory != "reset" and K > 1:
                # Bind a local argument to a declaration with maximal current
                # premise score, retain both keyed slots across later visits.
                logits = self.readout(s, types)["prem_logits"]
                reg = torch.zeros_like(e)
                for b, row in enumerate(types):
                    hyp = torch.where(row == dag.NODE_TYPE_HYP)[0]
                    decl = torch.where((row == dag.NODE_TYPE_INFILE) | (row == dag.NODE_TYPE_CROSS))[0]
                    if not len(hyp) or not len(decl):
                        continue
                    i, j = hyp[logits[b, hyp].argmax()], decl[logits[b, decl].argmax()]
                    a, c = i, j
                    if memory == "sham":
                        a = hyp.roll(1)[logits[b, hyp].argmax()]
                        c = decl.roll(1)[logits[b, decl].argmax()]
                    reg[b, a] = 0.5 * e[b, j]
                    reg[b, c] = 0.5 * e[b, i]
        ro = self.readout(s, types)
        ro["loop_state"] = s
        return ro


def batch(xs):
    def stack(name):
        return torch.from_numpy(np.stack([getattr(s, name) for s in xs]))
    return stack("node_feats"), stack("node_types"), stack("edge_types")


def train(arm, seed, tr):
    torch.manual_seed(seed)
    model = FlatDAGReasoner() if arm == "flat" else Loop(arm)
    gen = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
    logs = []
    for _ in range(10):
        order = gen.permutation(len(tr))
        losses = []
        for j in range(0, len(tr), 128):
            xs = [tr[i] for i in order[j:j+128]]
            opt.zero_grad(set_to_none=True)
            out = model(*batch(xs), K=6)
            fam = torch.tensor([s.y_fam for s in xs])
            pos = torch.tensor(np.stack([s.y_prem_pos for s in xs])).float()
            valid = torch.tensor(np.stack([s.cand_mask for s in xs]))
            bce = F.binary_cross_entropy_with_logits(out["prem_logits"], pos, reduction="none",
                                                    pos_weight=torch.tensor(5.))
            loss = F.cross_entropy(out["fam_logits"], fam) + 1.4 * bce[valid].mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            if arm != "flat":
                model.cap()
            losses.append(float(loss.detach()))
        sched.step()
        logs.append(float(np.mean(losses)))
    meta = dict(n=model.count_params(), loss=logs,
                weights=digest(b"".join(x.detach().numpy().tobytes() for x in model.parameters())))
    if arm in ["dense", "soft"]:
        meta["sigma1"] = float(torch.linalg.svdvals(model.adapter.w_s.detach())[0])
    return model.eval(), meta


@torch.no_grad()
def infer(model, arm, va):
    configs = [(arm, 4, {})] if arm == "flat" else [
        (arm, k, {}) for k in DEPTHS]
    if arm == "soft":
        configs.extend([("shuffled", 6, dict(shuffle=True)),
                        ("bind", 6, dict(memory="bind")), ("sham", 6, dict(memory="sham"))])
    results = {}
    for case in va:
        x = batch([case])
        rows = {}
        for name, k, kw in configs:
            t = time.perf_counter_ns()
            out = model(*x, K=k, **kw)
            fam = out["fam_logits"][0].softmax(0).tolist()
            prem = out["prem_logits"][0].masked_fill(~torch.from_numpy(case.cand_mask), -1e4)
            i = int(prem.argmax())
            dt = time.perf_counter_ns() - t
            rows[name + str(k)] = [np.round(fam, 6).tolist(), case.cand_names[i],
                                   round(float(out["loop_state"][0,0].norm()), 4), dt]
        results[case.task_id] = rows
    return results


if __name__ == "__main__":
    start = time.perf_counter()
    tr, va = graphs()
    elapsed = time.perf_counter()-start
    print(len(tr), len(va), elapsed, flush=True)
    write(OUT/"graphs.json", dict(train=sorted({s.module for s in tr}),
          validation=sorted({s.module for s in va}), train_steps=len(tr),
          graph_seconds_including_train=elapsed,
          slots={s.task_id: [n for n in s.cand_names if n] for s in va}))
    for seed in SEEDS:
        for arm in ["flat", "dense", "soft", "add"]:
            t = time.perf_counter()
            model, meta = train(arm, seed, tr)
            meta["fit_seconds"] = time.perf_counter()-t
            print(seed, arm, meta, flush=True)
            write(OUT/f"{arm}-{seed}.json", dict(meta=meta, cases=infer(model, arm, va)))
