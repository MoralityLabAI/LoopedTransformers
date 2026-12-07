"""Compare the port against a clean pinned DataGoblin checkout on CPU; no weights."""
import argparse
import subprocess
import sys
from pathlib import Path
import torch
from aleph_backend import Config, Aleph, SOURCE


def main():
    p=argparse.ArgumentParser(); p.add_argument('datagoblin',type=Path); a=p.parse_args(); root=a.datagoblin.resolve()
    if subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()!=SOURCE: raise SystemExit('DataGoblin revision mismatch')
    engine='Agonist/cpu_runner/engine.py'
    if subprocess.check_output(['git','-C',str(root),'hash-object',engine],text=True).strip()!='91cd38beb73edb91a451f7922f63bb3f527e4336': raise SystemExit('DataGoblin engine blob mismatch')
    sys.path.insert(0,str(root)); from Agonist.cpu_runner.engine import Config as UpConfig, AlephCPU
    torch.set_num_threads(1); torch.manual_seed(42)
    c=Config(width=32,vocab=17,heads=4,kv=2,core_ff=64,context=64,blocks=4,core_start=1,core_end=3,shell_ff=48)
    u=UpConfig(width=c.width,vocab=c.vocab,heads=c.heads,kv=c.kv,core_ff=c.core_ff,context=c.context,num_physical_blocks=c.blocks,core_start=c.core_start,core_end=c.core_end,shell_ff=c.shell_ff)
    ref=AlephCPU(u).eval(); m=Aleph(c).eval(); m.load_state_dict(ref.state_dict(),strict=True)
    assert tuple(ref.make_schedule(c.reasoning,c.answer))==c.word
    worst=0.
    for seed in range(16):
        ids=torch.randint(c.vocab,(1,12),generator=torch.Generator().manual_seed(seed)); y=ref.reference(ids,c.reasoning,c.answer)[0]; z=m.reference(ids[0].tolist()); torch.testing.assert_close(z,y,atol=5e-5,rtol=5e-5); assert torch.equal(z.argmax(-1),y.argmax(-1)); worst=max(worst,float((z-y).abs().max()))
    print(f'Upstream FP32 fixture parity: 16/16, max absolute logit error {worst:.6g}')

if __name__=='__main__': main()
