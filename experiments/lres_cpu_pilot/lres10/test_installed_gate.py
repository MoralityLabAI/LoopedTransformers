"""LRES-15: actual pinned reader -> gate -> RMSNorm sensitivity, synthetic weights."""
import json
from importlib.metadata import version
from types import SimpleNamespace

import torch


def relative(x, y):
    return (x.float() - y.float()).norm(dim=-1) / x.float().norm(dim=-1).clamp_min(1e-12)


def run():
    assert version("transformers") == "5.24.0"
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopMessageAttentionResidual, Inkling2LoopMessageGate, Inkling2LoopRMSNorm,
    )

    torch.set_num_threads(1)
    width, rank = 2304, 16
    cfg = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18,
                          hidden_size=width, loop_gate_rank=rank, rms_norm_eps=1e-6,
                          _attn_implementation="eager")
    rows = []
    with torch.inference_mode():
        for seed in range(8):
            torch.manual_seed(151001 + seed)
            reader = Inkling2LoopMessageAttentionResidual(cfg).eval()
            reader.query.normal_(0., .5)
            gates = [Inkling2LoopMessageGate(cfg).eval() for _ in range(4)]
            norms = [Inkling2LoopRMSNorm(width, cfg.rms_norm_eps).eval() for _ in gates]
            for gate in gates:
                gate.down_proj.weight.normal_(0., (2*width)**-.5)
                gate.forget_gate_proj.weight.normal_(0., .5*rank**-.5)
                gate.message_gate_proj.weight.normal_(0., .5*rank**-.5)
            h = torch.randn(1, 4, 4, width)
            b2 = torch.randn(1, 4, 1, width)
            b3 = torch.randn(1, 4, width)
            for dtype in (torch.float32, torch.bfloat16):
                bank2, bank3 = b2.to(dtype), b3.to(dtype)
                messages = reader(bank2, bank3, 6)
                assert messages.dtype == torch.float32
                for stream, gate, norm in zip(range(4), gates, norms):
                    # The gate down projection sees the resident weight dtype;
                    # keep FP32 forget/message projections in both cases.
                    gate.down_proj.to(dtype=dtype)
                    hidden = h[...,stream,:].to(dtype)
                    message = messages[...,stream,:]
                    baseline = gate(hidden, message)
                    normal = norm(baseline)
                    assert baseline.dtype == normal.dtype == torch.float32
                    assert torch.isfinite(normal).all()
                    for dose in (.1, .25, .5):
                        beta = 1-dose
                        # All native calls use exact synthetic module implementations.
                        prebank = reader(bank2, (bank3.float()*beta).to(dtype), 6)[...,stream,:]
                        scaled = beta*message
                        bank_effect = norm(gate(hidden, prebank))
                        post_effect = norm(gate(hidden, scaled))
                        after_gate_effect = norm(beta*baseline)
                        assert torch.isfinite(post_effect).all()
                        assert torch.equal(norm(gate(hidden,message)),normal)
                        assert float(relative(normal,after_gate_effect).max()) < 1e-5
                        if dtype == torch.float32:
                            assert float(relative(normal,bank_effect).max()) < 1e-5
                        # Direct expansion of the installed gate equation.
                        def coeff(m):
                            x = torch.cat([gate.norm(hidden.float()),gate.norm(m.float())],dim=-1)
                            z = gate.down_proj(x.to(gate.down_proj.weight.dtype)).float()
                            return torch.tanh(gate.forget_gate_proj(z)),torch.tanh(gate.message_gate_proj(z))
                        f,g=coeff(message);fs,gs=coeff(scaled)
                        predicted=(1-fs)*hidden.float()+gs*scaled
                        torch.testing.assert_close(gate(hidden,scaled),predicted,rtol=1e-6,atol=1e-6)
                        assert float(relative(normal,post_effect).mean()) > 1e-4
                        rows.append(dict(seed=seed,stream=stream,bank_dtype=str(dtype),dose=dose,
                            bank_effect=float(relative(normal,bank_effect).mean()),
                            post_reader_effect=float(relative(normal,post_effect).mean()),
                            post_gate_effect=float(relative(normal,after_gate_effect).mean()),
                            forget_coefficient_change=float((f-fs).abs().mean()),
                            message_coefficient_change=float((g-gs).abs().mean())))
                    # Zeroing both gate projections makes the message branch inactive.
                    fw=gate.forget_gate_proj.weight.clone();gw=gate.message_gate_proj.weight.clone()
                    gate.forget_gate_proj.weight.zero_();gate.message_gate_proj.weight.zero_()
                    assert torch.equal(norm(gate(hidden,message)),norm(gate(hidden,.75*message)))
                    gate.forget_gate_proj.weight.copy_(fw);gate.message_gate_proj.weight.copy_(gw)
    result=dict(evidence="installed HF reader/gate/RMSNorm with synthetic weights",
                transformers=version("transformers"),width=width,synthetic_gate_rank=rank,cells=rows)
    print(json.dumps(result,allow_nan=False))
    print("PASS",len(rows),"reader-gate-norm cells; no checkpoint")

if __name__=="__main__":
    run()
