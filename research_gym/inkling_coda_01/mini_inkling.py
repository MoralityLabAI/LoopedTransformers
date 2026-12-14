"""Exact Inkling-2-Mini topology miniature looped transformer for local RTX 3050 control.

Evidence class: `trained_mini_inkling_topology_control` (strictly distinct from
pretrained `thinkingmachines/Inkling-2-Mini`).

Matches Inkling-2-Mini's structural topology:
  - 24 physical layers: 6 prelude (0..5), 12 weight-tied core (6..17) run 3 passes
    (visits 6..41), 6 coda (18..23, visits 42..47) -> 48 total visits.
  - Block-boundary `block_states` archiving every 6 visits (layers 5, 11, 17, 23).
  - Cross-pass `message_input` reader from previous-pass block states into core layers.
  - `final_input(block_states, state)` learned depth-attention bank mixer before
    final RMSNorm, unembedding `lm_head`, and `final_logit_softcapping = 30.0`.
  - Exact same `visit_address`, `logit_lens`, and empty-bank `coda_lens` semantics
    as archived `LoopedLensChallenge/outputs/swl01/contest/coda-candidate/lenses.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from gym import ALPHABET, digest, evaluate_task, require

# Compact fixed vocabulary for exact synthetic mod10/permutation tasks + control probe token
# Tokens 0..9 are digits '0'..'9' (exact 10 contextual digit IDs).
# Special tokens: 10=PAD, 11=BOS, 12=MOD10, 13=PERM, 14=SEP, 15=QUERY_FINAL, 16=QUERY_ECHO_START
VOCAB_SIZE = 32
TOK_PAD = 10
TOK_BOS = 11
TOK_MOD10 = 12
TOK_PERM = 13
TOK_SEP = 14
TOK_QUERY_FINAL = 15
TOK_QUERY_ECHO_START = 16


def encode_prefix_case(
    family: str, structure: list, start: int, n_steps: int = 4, query_token: int = TOK_QUERY_FINAL
) -> list[int]:
    """Deterministic fixed-length encoding of an n-step (1..4) task prefix.

    Step k always occupies the exact same absolute token positions regardless of `n_steps`.
    For `n_steps == 4`, identical to `encode_root_case`.
    Within every root, donor and recipient have IDENTICAL length and differ ONLY at index 2 (`start`).
    """
    sub = structure[:n_steps]
    if family == "mod10":
        return [TOK_BOS, TOK_MOD10, int(start), TOK_SEP, *[int(k) for k in sub], TOK_SEP, query_token]
    if family == "permutation":
        seq = [TOK_BOS, TOK_PERM, int(start)]
        for mapping in sub:
            seq.append(TOK_SEP)
            seq.extend(int(v) for v in mapping)
        seq.extend([TOK_SEP, query_token])
        return seq
    raise ValueError(f"unknown family: {family}")


def encode_root_case(family: str, structure: list, start: int, query_token: int = TOK_QUERY_FINAL) -> list[int]:
    """Deterministic fixed-length sequence encoding of a 4-step task root."""
    return encode_prefix_case(family, structure, start, n_steps=4, query_token=query_token)


@dataclass
class MiniInklingConfig:
    vocab_size: int = VOCAB_SIZE
    hidden_size: int = 128
    num_heads: int = 4
    num_hidden_layers: int = 24
    loop_layer_index_start: int = 6
    loop_layer_index_end: int = 18
    loop_num_passes: int = 3
    block_size: int = 6
    max_seq_len: int = 64
    final_logit_softcapping: float = 30.0
    rms_norm_eps: float = 1e-6


def visit_address(cfg: MiniInklingConfig, visit: int) -> tuple[int, int]:
    start, end, passes = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.loop_num_passes
    looped = end - start
    if not 0 <= visit < cfg.num_hidden_layers + looped * (passes - 1):
        raise ValueError(f"there is no layer visit {visit}")
    if visit < start:
        return visit, 0
    if visit < start + looped * passes:
        return start + (visit - start) % looped, (visit - start) // looped
    return visit - looped * (passes - 1), 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class BankMixer(nn.Module):
    """Depth-attention mixer over archived `block_states` + current `state` (mirrors Inkling `final_input` / block mix)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.state_bias = nn.Parameter(torch.tensor(2.0))
        self.norm = RMSNorm(dim, eps)
        self.scale = dim ** -0.5

    def forward(self, bank: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # bank: [B, T, K, D], state: [B, T, D]
        if bank.shape[-2] == 0:
            weights = state.new_ones((*state.shape[:-1], 1))
            return state, weights
        candidates = torch.cat((bank, state.unsqueeze(-2)), dim=-2)  # [B, T, K+1, D]
        normed = self.norm(candidates).float()
        scores = torch.einsum("btkd,d->btk", normed, self.query.float()) * self.scale
        scores = scores.clone()
        scores[..., -1] = scores[..., -1] + self.state_bias.float()
        weights = scores.softmax(dim=-1)
        mixed = torch.einsum("btk,btkd->btd", weights, candidates.float()).to(state.dtype)
        return mixed, weights


class MiniInklingLayer(nn.Module):
    def __init__(self, cfg: MiniInklingConfig, layer_index: int):
        super().__init__()
        self.layer_index = layer_index
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.hidden_size // cfg.num_heads
        self.is_block_boundary = (layer_index + 1) % cfg.block_size == 0
        self.is_block_entry = layer_index > 0 and (layer_index % cfg.block_size == 0)
        self.is_core = cfg.loop_layer_index_start <= layer_index < cfg.loop_layer_index_end

        self.input_mix = BankMixer(cfg.hidden_size, cfg.rms_norm_eps) if self.is_block_entry else None
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.mlp_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp_up = nn.Linear(cfg.hidden_size, cfg.hidden_size * 2, bias=False)
        self.mlp_down = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        if self.is_core:
            self.msg_gate = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
            self.msg_scale = nn.Parameter(torch.full((1,), 0.05))

        # Pre-norm residual initialization scaled by physical depth so 48 visits stay well-conditioned
        resid_std = 0.02 / math.sqrt(2.0 * cfg.num_hidden_layers)
        for mod in (self.q_proj, self.k_proj, self.v_proj, self.mlp_up):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.o_proj.weight, mean=0.0, std=resid_std)
        nn.init.normal_(self.mlp_down.weight, mean=0.0, std=resid_std)
        if self.is_core:
            nn.init.normal_(self.msg_gate.weight, mean=0.0, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_states: torch.Tensor,
        messages: torch.Tensor | None = None,
        causal_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, T, D = hidden_states.shape
        if self.input_mix is not None:
            mixed, _ = self.input_mix(block_states, hidden_states)
        else:
            mixed = hidden_states
        if self.is_core and messages is not None:
            mixed = mixed + (self.msg_scale.to(mixed.dtype) * torch.tanh(self.msg_gate(messages)))

        h = self.attn_norm(mixed)
        q = self.q_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        resid = hidden_states + self.o_proj(out)

        m = self.mlp_norm(resid)
        a, b = self.mlp_up(m).chunk(2, dim=-1)
        resid = resid + self.mlp_down(F.silu(a) * b)
        return resid


class MiniInklingModel(nn.Module):
    def __init__(self, cfg: MiniInklingConfig | None = None):
        super().__init__()
        self.config = cfg or MiniInklingConfig()
        c = self.config
        self.embed = nn.Embedding(c.vocab_size, c.hidden_size)
        self.pos_embed = nn.Embedding(c.max_seq_len, c.hidden_size)
        self.layers = nn.ModuleList([MiniInklingLayer(c, i) for i in range(c.num_hidden_layers)])
        self.final_input = BankMixer(c.hidden_size, c.rms_norm_eps)
        self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)

    def _causal_mask(self, T: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.ones((T, T), dtype=torch.bool, device=device), diagonal=1).view(1, 1, T, T)

    def logit_lens(self, h: torch.Tensor) -> torch.Tensor:
        """Unsoftcapped direct norm + unembedding (mirrors archived `lenses.logit_lens`)."""
        return self.lm_head(self.norm(h))

    def coda_lens(
        self,
        state: torch.Tensor,
        position: int,
        bank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Replay native coda layers 18..23 + `final_input` + `logit_lens`.

        When `bank is None`, uses an EMPTY block bank (exact archived competition
        `lenses.coda_lens` semantics). When `bank` is provided, uses the actual
        populated `block_states` bank (native-bank coda diagnostic).
        """
        T = state.shape[1]
        mask = self._causal_mask(T, state.device)
        if bank is None:
            cur_bank = state.new_empty((*state.shape[:-1], 0, state.shape[-1]))
        else:
            cur_bank = bank
        cur = state
        for layer_idx in range(self.config.loop_layer_index_end, self.config.num_hidden_layers):
            layer = self.layers[layer_idx]
            updated = layer(cur, cur_bank, messages=None, causal_mask=mask)
            if layer.is_block_boundary:
                cur_bank = torch.cat((cur_bank, cur.unsqueeze(-2)), dim=-2)
            cur = updated
        head_in = self.final_input(cur_bank, cur)[0][:, position].to(cur.dtype)
        return self.logit_lens(head_in)

    def forward_with_trace(
        self,
        input_ids: torch.Tensor,
        capture_visits: tuple[int, ...] = (),
        edit_visit: int | None = None,
        edit_fn=None,
        edit_bank_at_visit: dict[int, torch.Tensor] | None = None,
        edit_state_at_visit: dict[int, torch.Tensor] | None = None,
    ) -> dict:
        """Full 48-visit Inkling forward with exact pre-layer capture & intervention hooks."""
        B, T = input_ids.shape
        device = input_ids.device
        pos = torch.arange(T, device=device).unsqueeze(0)
        state = self.embed(input_ids) + self.pos_embed(pos)
        mask = self._causal_mask(T, device)
        bank = state.new_empty((B, T, 0, self.config.hidden_size))
        prev_pass_msg = None

        c = self.config
        schedule = (
            [(i, 0) for i in range(c.loop_layer_index_start)]
            + [
                (i, p)
                for p in range(c.loop_num_passes)
                for i in range(c.loop_layer_index_start, c.loop_layer_index_end)
            ]
            + [(i, 0) for i in range(c.loop_layer_index_end, c.num_hidden_layers)]
        )
        assert len(schedule) == 48

        captured_states = {}
        captured_banks = {}
        prewrite_state = None
        postwrite_state = None

        for visit, (layer_idx, pass_idx) in enumerate(schedule):
            if edit_bank_at_visit and visit in edit_bank_at_visit:
                bank = edit_bank_at_visit[visit].to(device=state.device, dtype=state.dtype)
            if edit_state_at_visit and visit in edit_state_at_visit:
                state = edit_state_at_visit[visit].to(device=state.device, dtype=state.dtype)

            if edit_visit is not None and visit == edit_visit and edit_fn is not None:
                prewrite_state = state.detach().clone()
                state = edit_fn(state, bank)
                postwrite_state = state.detach().clone()

            if visit in capture_visits:
                captured_states[visit] = state.detach().clone()
                captured_banks[visit] = bank.detach().clone()

            layer = self.layers[layer_idx]
            msg = prev_pass_msg if (layer.is_core and pass_idx > 0) else None
            updated = layer(state, bank, messages=msg, causal_mask=mask)
            if layer.is_block_boundary:
                bank = torch.cat((bank, state.unsqueeze(-2)), dim=-2)
                if layer_idx == c.loop_layer_index_end - 1:
                    prev_pass_msg = updated
            state = updated

        head_in, final_weights = self.final_input(bank, state)
        raw_logits = self.lm_head(self.norm(head_in))
        cap = c.final_logit_softcapping
        logits = torch.tanh(raw_logits / cap) * cap if cap else raw_logits
        return {
            "logits": logits,
            "raw_logits": raw_logits,
            "captured_states": captured_states,
            "captured_banks": captured_banks,
            "prewrite_state": prewrite_state,
            "postwrite_state": postwrite_state,
            "final_bank": bank.detach().clone(),
            "final_mix_weights": final_weights.detach().clone(),
        }


def generate_disjoint_train_roots(seed: int, count: int, forbidden_root_ids: set[str]) -> list[dict]:
    """Generate training roots strictly disjoint from fit/dev/calibration manifests."""
    rng = random.Random(seed)
    roots = []
    seen = set(forbidden_root_ids)
    while len(roots) < count:
        family = "mod10" if len(roots) % 2 == 0 else "permutation"
        if family == "mod10":
            structure = [rng.randrange(1, 10) for _ in range(4)]
        else:
            structure = [rng.sample(range(10), 10) for _ in range(4)]
        rid = digest([family, structure])
        if rid in seen:
            continue
        seen.add(rid)
        cases = []
        for start in range(10):
            ans = evaluate_task(family, structure, start)
            cases.append({
                "start": start,
                "trace": [int(t) for t in ans["trace"]],
                "intermediate": int(ans["intermediate"]),
                "final": int(ans["final"]),
            })
        roots.append({"root_id": rid, "family": family, "structure": structure, "cases": cases})
    return roots


def train_mini_inkling(
    forbidden_root_ids: set[str],
    out_dir: Path,
    device: str = "cuda",
    train_seed: int = 9121200,
    n_train_roots: int = 4000,
    steps: int = 1500,
    batch_size: int = 80,
) -> dict:
    """Train mini_inkling strictly on final-digit + start-echo targets (NO intermediate loss!).

    Uses complete 10-start root batching (zero marginal digit imbalance per batch) and
    independent per-family proficiency-gated final-only horizon curriculum (`1 -> 2 -> 3 -> 4`
    with continuous replay + `QUERY_ECHO_START` preservation), strictly disjoint from
    fit/dev/calibration roots and with ZERO intermediate supervision on any multi-step prompt.
    """
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    torch.manual_seed(train_seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(train_seed)
    all_roots = generate_disjoint_train_roots(train_seed, n_train_roots + 128, forbidden_root_ids)
    require(not ({r["root_id"] for r in all_roots} & forbidden_root_ids), "train/eval overlap detected")
    val_roots = all_roots[:128]
    roots = all_roots[128:]
    roots_by_fam = {
        "mod10": [r for r in roots if r["family"] == "mod10"],
        "permutation": [r for r in roots if r["family"] == "permutation"],
    }

    # Pre-encoded exact all-90 1-step mod10 batch (zero marginal variance)
    m1_all_x = torch.tensor(
        [encode_prefix_case("mod10", [k, 1, 1, 1], s, 1, TOK_QUERY_FINAL) for s in range(10) for k in range(1, 10)],
        dtype=torch.long,
        device=dev,
    )
    m1_all_y = torch.tensor([(s + k) % 10 for s in range(10) for k in range(1, 10)], dtype=torch.long, device=dev)

    # Internal 1/2/3/4-step train-split validation tensors (never touches fit/dev/calibration)
    val_tensors = {}
    for fam in ("mod10", "permutation"):
        for ns in (1, 2, 3, 4):
            v_seqs, v_y = [], []
            for r in val_roots:
                if r["family"] != fam:
                    continue
                for c in r["cases"][:4]:
                    v_seqs.append(encode_prefix_case(fam, r["structure"], c["start"], ns, TOK_QUERY_FINAL))
                    v_y.append(c["trace"][ns - 1])
            val_tensors[(fam, ns)] = (
                torch.tensor(v_seqs, dtype=torch.long, device=dev),
                torch.tensor(v_y, dtype=torch.long, device=dev),
            )
        e_seqs, e_y = [], []
        for r in val_roots:
            if r["family"] != fam:
                continue
            for c in r["cases"][:4]:
                e_seqs.append(encode_root_case(fam, r["structure"], c["start"], TOK_QUERY_ECHO_START))
                e_y.append(c["start"])
        val_tensors[(fam, "echo")] = (
            torch.tensor(e_seqs, dtype=torch.long, device=dev),
            torch.tensor(e_y, dtype=torch.long, device=dev),
        )

    model = MiniInklingModel(MiniInklingConfig()).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=0.01)
    warmup_steps = min(40, max(10, steps // 30))

    def lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(warmup_steps)
        prog = float(s - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    rng = random.Random(train_seed + 1)

    t0 = __import__("time").monotonic()
    use_bf16_export = dev.type == "cuda" and torch.cuda.is_bf16_supported()
    roots_per_batch = max(4, batch_size // 10)  # complete 10-start roots -> exact 0 marginal imbalance

    @torch.no_grad()
    def eval_internal_val() -> dict[str, float]:
        model.eval()
        out_m = {}
        for fam in ("mod10", "permutation"):
            for ns in (1, 2, 3, 4):
                vx, vy = val_tensors[(fam, ns)]
                vp = model.forward_with_trace(vx)["logits"][:, -1, :10].argmax(dim=-1)
                out_m[f"{fam}_{ns}step_acc"] = round(float((vp == vy).float().mean().item()), 4)
            ex, ey = val_tensors[(fam, "echo")]
            ep = model.forward_with_trace(ex)["logits"][:, -1, :10].argmax(dim=-1)
            out_m[f"{fam}_echo_acc"] = round(float((ep == ey).float().mean().item()), 4)
        model.train()
        return out_m

    def sample_root_batch(fam: str, ns: int, query_tok: int = TOK_QUERY_FINAL) -> tuple[torch.Tensor, torch.Tensor]:
        if fam == "mod10" and ns == 1 and query_tok == TOK_QUERY_FINAL:
            return m1_all_x, m1_all_y
        pool = roots_by_fam[fam]
        chosen = [pool[rng.randrange(len(pool))] for _ in range(roots_per_batch)]
        xs, ys = [], []
        for r in chosen:
            for c in r["cases"]:
                xs.append(encode_prefix_case(fam, r["structure"], c["start"], ns, query_tok))
                ys.append(c["start"] if query_tok == TOK_QUERY_ECHO_START else c["trace"][ns - 1])
        return torch.tensor(xs, dtype=torch.long, device=dev), torch.tensor(ys, dtype=torch.long, device=dev)

    stage = {"mod10": 1, "permutation": 1}
    history = []
    final_step = steps
    for step in range(1, steps + 1):
        model.train()
        total_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for fam in ("mod10", "permutation"):
            st = stage[fam]
            if st == 1:
                ns = 1
            else:
                # 70% focus on current frontier stage, 30% replay of earlier mastered stages
                ns = st if rng.random() < 0.70 else rng.randrange(1, st)
            # 12% of steps train unrelated echo-start preservation on 4-step prompts
            if step > 120 and rng.random() < 0.12:
                x, y = sample_root_batch(fam, 4, TOK_QUERY_ECHO_START)
            else:
                x, y = sample_root_batch(fam, ns, TOK_QUERY_FINAL)
            out = model.forward_with_trace(x)
            loss = F.cross_entropy(out["logits"][:, -1, :], y) * 0.5
            loss.backward()
            total_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 50 == 0 or step == steps:
            vm = eval_internal_val()
            # Advance each family's frontier horizon independently once current frontier is mastered
            for fam in ("mod10", "permutation"):
                st = stage[fam]
                if st < 4 and vm[f"{fam}_{st}step_acc"] >= 0.88:
                    stage[fam] = st + 1
            if step == 1 or step % 100 == 0 or step == steps:
                elapsed = round(__import__("time").monotonic() - t0, 1)
                row = {"step": step, "loss": round(total_loss, 5), "elapsed_s": elapsed, "stages": dict(stage), **vm}
                history.append(row)
                print(
                    f"  [mini_inkling] step {step}/{steps} ({elapsed}s) loss={total_loss:.4f} st={stage['mod10']}/{stage['permutation']} "
                    f"m[1/2/3/4]={vm['mod10_1step_acc']:.2f}/{vm['mod10_2step_acc']:.2f}/{vm['mod10_3step_acc']:.2f}/{vm['mod10_4step_acc']:.2f} "
                    f"p[1/2/3/4]={vm['permutation_1step_acc']:.2f}/{vm['permutation_2step_acc']:.2f}/{vm['permutation_3step_acc']:.2f}/{vm['permutation_4step_acc']:.2f} "
                    f"echo={0.5*(vm['mod10_echo_acc']+vm['permutation_echo_acc']):.2f}",
                    flush=True,
                )
            if (
                step >= 400
                and vm["mod10_4step_acc"] >= 0.96
                and vm["permutation_4step_acc"] >= 0.94
                and vm["mod10_echo_acc"] >= 0.98
                and vm["permutation_echo_acc"] >= 0.98
            ):
                final_step = step
                print(f"  [mini_inkling] converged cleanly at step {step}; stopping early.", flush=True)
                break

    # Export in BF16 on CUDA to match native Inkling BF16 arithmetic & postcast dose calibration
    if use_bf16_export:
        model = model.to(torch.bfloat16)
    model.eval()
    final_val = eval_internal_val()
    use_bf16 = use_bf16_export
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "mini_inkling.pt"
    torch.save({"config": model.config.__dict__, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    receipt = {
        "schema_version": 1,
        "evidence_class": "trained_mini_inkling_topology_control",
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "dtype": "bfloat16" if use_bf16 else "float32",
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_seed": train_seed,
        "n_train_roots": n_train_roots,
        "n_internal_val_roots": len(val_roots),
        "disjoint_from_fit_dev_cal": True,
        "training_horizons": [1, 2, 3, 4],
        "intermediate_supervision_used": False,
        "steps_planned": steps,
        "steps_completed": final_step,
        "batch_size": batch_size,
        "elapsed_seconds": round(__import__("time").monotonic() - t0, 2),
        "final_internal_val": final_val,
        "loss_history": history,
        "checkpoint_sha256": ckpt_sha,
    }
    (out_dir / "train_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt
