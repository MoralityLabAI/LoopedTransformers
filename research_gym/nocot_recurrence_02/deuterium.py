"""Recover the synthetic engineering pilot and its head edits on fresh roots."""
import hashlib
import json
from pathlib import Path
import resource
import time

import torch
from experiments.deuterium.steering import toy_data
from param_decomp.experiments.metta_amalgam.model import RecursiveGateTRM


def verified(path, expected):
    assert hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == expected
    return torch.load(path, weights_only=True)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    source = Path(".deps/native/mechinterp/deuterium/experiments/deuterium")
    root = source / "results/followup/pilot/seed_997"
    cfg = json.loads((source / "protocol.json").read_text())["new_toy_lane"]
    cfg["data"]["calibration_rows"] = 128
    x,y,identity = toy_data(cfg, 852713, "calibration")
    sha = "6d00f2a060d9758e3237f4dba8567dbedbb382fb9c6dc801b1c9e2a2c374b3dd"
    model = RecursiveGateTRM(cfg["input_dim"], cfg["hidden_dim"], 3, cfg["recursive_steps"]).eval()
    model.load_state_dict(verified(root/"base_model.pt", sha))
    edits = verified(root/"selected_edits.pt","8bd4f1e76db76a4dfc341da6c4a91cc3327ab190ea9d97ebfddebe6a129e730e")
    q = model(x[:64]).argmax(-1)
    correct = int((q==y[:64]).sum())
    majority = int(y[:64].bincount().max())
    passed = correct>=48 and correct>=majority+7
    rows=[]
    original=model.head.weight.clone()
    if passed:
        for arm,delta in {"dense":edits["sham"],"reset":edits["sham"],**edits}.items():
            model.head.weight.copy_(original+delta)
            for i in range(64,128):
                t=time.perf_counter()
                init=model.input_proj(x[i:i+1]).tanh()
                h=init
                for depth in range(1,17):
                    if arm=="reset": h=init
                    h=model.norm(h+model.transition(h).tanh())
                    if depth not in (1,2,3,4,6,8,16):continue
                    pred=int(model.head(h).argmax(-1).item())
                    if depth==3 and arm=="dense":
                        assert torch.allclose(model.head(h),model(x[i:i+1]),atol=1e-6)
                    rows.append(dict(root=hashlib.sha256(x[i].numpy().tobytes()).hexdigest(),arm=arm,
                        depth=depth,visits=depth,generated_tokens=0,correct=pred==int(y[i]),prediction=pred,
                        target=int(y[i]),core_matmul_flops=2*(16*32+depth*32*32+32*3),
                        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        latency_ms=(time.perf_counter()-t)*1000))
    report=dict(gym="Deuterium/followup-pilot",seed=997,checkpoint_sha256=sha,bank_sha256=identity,
        qualification=dict(correct=correct,n=64,threshold="48 and >= empirical majority + 7",
        chance=1/3,constant_correct=majority,passed=passed),rows=rows,ncri=None,ncki=None)
    Path("capture/capture.json").write_text(json.dumps(report))


if __name__=="__main__":
    main()
