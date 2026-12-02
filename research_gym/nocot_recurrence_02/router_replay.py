"""Replay frozen InkyNano dispatch heads against previously released native traces."""
import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from prompt_matrix import PromptController, cases_and_labels, features, load_targets


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    root=Path(".deps/source/InkyNano/prompt_matrix_receipts/mixed-storyworld")
    files=json.loads((root/"manifest.json").read_text())["artifacts"]
    for key in ("capture/routing.jsonl","cases.jsonl","controllers/trm.pt","controllers/ldt.pt"):
        assert hashlib.file_digest((root/key).open("rb"),"sha256").hexdigest()==files[key]
    cases=cases_and_labels(root/"cases.jsonl")
    settings=json.loads((root/"controllers/training.json").read_text())
    target,provenance=load_targets(cases,root/"capture/routing.jsonl",settings["published_composition_sha256"])
    indices=[i for i,r in enumerate(cases) if r["split"]=="dev"]
    x=torch.from_numpy(np.stack([features(cases[i]) for i in indices]))
    y=torch.from_numpy(target[indices])
    report=dict(teacher_routing_sha256=provenance[0],runtime=provenance[1],original_settings=settings,
                unit="three previously spent development roots, each with two prompt modes",measure="mean native expert mass at top eight per phase and layer",rows=[])
    def score(arm,depth,logits,visits):
        mass=y.gather(-1,logits.topk(8).indices).sum(-1).mean((1,2)).tolist()
        for i,value in zip(indices,mass,strict=True):
            report["rows"].append(dict(root=cases[i]["root"],mode=cases[i]["mode"],arm=arm,rounds=depth,visits=visits,expert_mass=value))
    score("hindsight",0,y,0)
    for name in ("ldt","trm"):
        data=torch.load(root/f"controllers/{name}.pt",weights_only=True)
        model=PromptController.from_checkpoint(data)
        counter=[]
        hook=model.message.register_forward_hook(lambda *_:counter.append(1))
        score(name+"_prior",0,model.log_prior.expand_as(y),0)
        for depth in ((1,) if name=="ldt" else (1,2,3,4,6,8,16)):
            model.rounds=depth
            counter.clear()
            logits=model(x)
            assert len(counter)==(1 if name=="ldt" else 3*depth)
            score(name,depth,logits,len(counter))
        hook.remove()
    Path("capture/routing-mass.json").write_text(json.dumps(report))


if __name__=="__main__":
    main()
