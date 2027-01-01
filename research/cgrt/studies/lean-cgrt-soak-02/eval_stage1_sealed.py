"""One-shot Stage 1 evaluation for locked TacticLM and PPT finalists.

Evaluates checkpoints strictly read-only on `val` or untouched `test_family`
(`sealed_eval`), never used during training or checkpoint selection.
Reports:
  - TacticLM: bits-per-byte (BPB), teacher-forced token accuracy, greedy
    exact-match accuracy, and per-theorem mean BPB for theorem-clustered
    paired bootstrap 95% CIs (2000 resamples; zero step pseudoreplication).
  - PPT: ranking loss, top-1 accuracy, AUROC, negative rejection rate, and
    per-theorem mean top-1 / loss for theorem-clustered paired bootstrap CIs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import presets as soak_presets  # noqa: E402
from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402
from lcgrt.train import sha256  # noqa: E402
from ppt_gym.core import PlasticProofTransformer, supervised_loss  # noqa: E402


def cluster_bootstrap_ci(
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over theorem roots (keys), never individual steps."""
    keys = sorted(set(vals_a) & set(vals_b))
    if not keys:
        return {"error": "no shared theorem roots"}
    a = np.array([vals_a[k] for k in keys], dtype=np.float64)
    b = np.array([vals_b[k] for k in keys], dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n_theorems": len(keys),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def _load_tlm_rows(data: str, split: str) -> list[dict[str, Any]]:
    p = lcgrt_cfg.DATA_ROOT / data / f"{split}.jsonl.gz"
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if lcgrt_tlm.usable(r):
                rows.append(r)
    return rows


@torch.no_grad()
def eval_tlm_checkpoint(
    run_dir: Path,
    data: str,
    split: str,
    which: str = "best",
    batch_size: int = 32,
    greedy_exact: bool = True,
    fast_steps: int | None = None,
) -> dict[str, Any]:
    soak_presets.register_all()
    pt_path = run_dir / f"{which}.pt"
    if not pt_path.exists():
        pt_path = run_dir / "latest.pt"
        which = "latest"
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg = lcgrt_tlm.TLMConfig(**ck["config"])
    model = lcgrt_tlm.TacticLM(cfg)
    state = ck["ema"] if ("ema" in ck and cfg.arch == "trm") else ck["model"]
    model.load_state_dict(state)
    model.eval()

    rows = _load_tlm_rows(data, split)
    store = lcgrt_tlm.Store(lcgrt_tlm.pack(data, split))
    assert store.n == len(rows), f"row count mismatch: {store.n} vs {len(rows)}"

    tot_nll = 0.0
    tot_tok = 0
    tok_ok = 0
    seq_exact_tf = 0
    seq_exact_greedy = 0
    thm_nll: dict[str, float] = defaultdict(float)
    thm_tok: dict[str, int] = defaultdict(int)
    thm_em: dict[str, list[int]] = defaultdict(list)

    for i in range(0, store.n, batch_size):
        j = min(store.n, i + batch_size)
        b = store.batch(np.arange(i, j), "cpu")
        mem, mmask = model.encode(b["enc"], b["enc_mask"], fast_steps)
        lg = model.decode(b["dec_in"], mem, mmask)  # [B, TGT, V]
        tgt = b["target"]
        mask = tgt != lcgrt_tlm.PAD
        loss_tok = F.cross_entropy(
            lg.reshape(-1, lcgrt_tlm.VOCAB),
            tgt.reshape(-1),
            ignore_index=lcgrt_tlm.PAD,
            reduction="none",
        ).reshape(tgt.shape)
        preds = lg.argmax(-1)
        for bi in range(j - i):
            r = rows[i + bi]
            uid = r.get("theorem_uid") or r.get("decl") or str(i + bi)
            m = mask[bi]
            n_t = int(m.sum().item())
            l_sum = float(loss_tok[bi][m].sum().item())
            tot_nll += l_sum
            tot_tok += n_t
            tok_ok += int(((preds[bi] == tgt[bi]) & m).sum().item())
            if bool(((preds[bi] == tgt[bi]) | ~m).all().item()):
                seq_exact_tf += 1
            thm_nll[uid] += l_sum
            thm_tok[uid] += n_t
        if greedy_exact:
            B = j - i
            seq = torch.full((B, 1), lcgrt_tlm.BOS, dtype=torch.long)
            done = torch.zeros(B, dtype=torch.bool)
            for _ in range(lcgrt_tlm.TGT):
                nxt = model.decode(seq, mem, mmask)[:, -1].argmax(-1)
                nxt = torch.where(done, torch.full_like(nxt, lcgrt_tlm.PAD), nxt)
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                done |= nxt == lcgrt_tlm.EOS
                if bool(done.all()):
                    break
            for bi in range(B):
                r = rows[i + bi]
                uid = r.get("theorem_uid") or r.get("decl") or str(i + bi)
                toks = seq[bi, 1:].tolist()
                if lcgrt_tlm.EOS in toks:
                    toks = toks[: toks.index(lcgrt_tlm.EOS)]
                gold = lcgrt_tlm.norm_tactic(r["tactic"])
                pred = bytes([c for c in toks if c < 256]).decode("utf-8", "replace")
                hit = int(lcgrt_tlm.norm_tactic(pred) == gold)
                seq_exact_greedy += hit
                thm_em[uid].append(hit)

    bpb_by_thm = {u: round(thm_nll[u] / max(1, thm_tok[u]) / math.log(2), 6) for u in thm_tok}
    em_by_thm = {u: float(np.mean(v)) for u, v in thm_em.items()} if greedy_exact else {}
    return {
        "runner": "lcgrt.tactic_lm",
        "run": run_dir.name,
        "checkpoint": which,
        "checkpoint_sha256": sha256(pt_path),
        "step": int(ck.get("step", -1)),
        "preset": ck.get("preset"),
        "arch": cfg.arch,
        "fast_steps": fast_steps or cfg.fast_steps,
        "n_params": lcgrt_tlm.count_parameters(model)["total"],
        "split": split,
        "n_states": store.n,
        "n_theorems": len(bpb_by_thm),
        "bits_per_byte": round(tot_nll / max(1, tot_tok) / math.log(2), 4),
        "token_acc": round(tok_ok / max(1, tot_tok), 4),
        "teacher_forced_exact": round(seq_exact_tf / max(1, store.n), 4),
        "greedy_exact": round(seq_exact_greedy / max(1, store.n), 4) if greedy_exact else None,
        "bpb_by_theorem": bpb_by_thm,
        "greedy_exact_by_theorem": em_by_thm,
    }


@torch.no_grad()
def eval_ppt_checkpoint(
    run_dir: Path,
    data: str,
    split: str,
    which: str = "latest",
    depth: int = 4,
) -> dict[str, Any]:
    soak_presets.register_all()
    cfg_json = json.loads((run_dir / "config.json").read_text())
    preset = cfg_json["identity"]["preset"]
    cfg = soak_presets.PPT_SPECS[preset]
    pt_path = run_dir / f"{which}.pt"
    ck = torch.load(pt_path, map_location="cpu", weights_only=False)
    model = PlasticProofTransformer(cfg)
    model.load_state_dict(ck["model"])
    model.eval()

    rows = [
        json.loads(ln)
        for ln in (lcgrt_cfg.DATA_ROOT / data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    top1 = neg_rej = neg_tot = 0
    pos_scores: list[float] = []
    neg_scores: list[float] = []
    losses: list[float] = []
    thm_top1: dict[str, list[int]] = defaultdict(list)
    thm_loss: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        outs = model(
            r["goal"],
            r["candidates"],
            depth=depth,
            checks_remaining=min(8, max(1, r.get("checks_remaining", 4))),
            return_all=True,
        )
        lv = float(supervised_loss(outs, tuple(r["labels"])))
        losses.append(lv)
        lg = outs[-1]["logits"]
        idx = int(lg.argmax().item())
        hit = int(r["labels"][idx] == 1)
        top1 += hit
        uid = r.get("root", str(len(losses)))
        thm_top1[uid].append(hit)
        thm_loss[uid].append(lv)
        for s, y in zip(lg.tolist(), r["labels"]):
            if y == 1:
                pos_scores.append(s)
            else:
                neg_scores.append(s)
                neg_tot += 1
                if s < 0.0:
                    neg_rej += 1
    auc = 0.5
    if pos_scores and neg_scores:
        comb = np.array(pos_scores + neg_scores)
        order = np.argsort(comb)
        ranks = np.empty(len(comb))
        ranks[order] = np.arange(1, len(comb) + 1)
        np_, nn_ = len(pos_scores), len(neg_scores)
        auc = float((ranks[:np_].sum() - np_ * (np_ + 1) / 2) / (np_ * nn_))
    return {
        "runner": "ppt_gym.core",
        "run": run_dir.name,
        "checkpoint": which,
        "checkpoint_sha256": sha256(pt_path),
        "step": int(ck.get("step", -1)),
        "preset": preset,
        "n_params": model.parameter_count(),
        "split": split,
        "n_states": len(rows),
        "n_theorems": len(thm_top1),
        "loss": round(float(np.mean(losses)), 4),
        "top1": round(top1 / max(1, len(rows)), 4),
        "auroc": round(auc, 4),
        "neg_logit_lt0_rate": round(neg_rej / max(1, neg_tot), 4),
        "top1_by_theorem": {u: float(np.mean(v)) for u, v in thm_top1.items()},
        "loss_by_theorem": {u: float(np.mean(v)) for u, v in thm_loss.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tlm-runs", nargs="*", default=[])
    ap.add_argument("--ppt-runs", nargs="*", default=[])
    ap.add_argument("--tlm-data", default="soak02-shared-tlm")
    ap.add_argument("--ppt-data", default="soak02-shared-ppt")
    ap.add_argument("--split", default="test_family")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ram-cap", default="5G")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    if sys.platform == "win32":
        Job(parse_size(a.ram_cap), priority="below_normal").assign_self()
    res: dict[str, Any] = {"split": a.split, "tlm": [], "ppt": []}
    for p in a.tlm_runs:
        r = eval_tlm_checkpoint(Path(p), a.tlm_data, a.split)
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_by_theorem")}), flush=True)
        res["tlm"].append(r)
    for p in a.ppt_runs:
        r = eval_ppt_checkpoint(Path(p), a.ppt_data, a.split)
        print(json.dumps({k: v for k, v in r.items() if not k.endswith("_by_theorem")}), flush=True)
        res["ppt"].append(r)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
