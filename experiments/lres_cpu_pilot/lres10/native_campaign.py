"""Registered matched-dose campaign; no calibration/test generation without --run."""
import argparse,json
from pathlib import Path
from matched_hooks import MatchedReader
from native_runner import run
from selection import SCHEMA,CAL_SEED,TEST_SEED,CAL_ARMS,test_arms,digest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('calibration','test'));p.add_argument('--selection',type=Path)
    p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',choices=('base','fpsolve'),default='base');p.add_argument('--sha256');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--cuda-budget-gib',type=float,default=5.);p.add_argument('--roots',type=int,default=8);p.add_argument('--max-new-tokens',type=int,default=128);p.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 2<=a.roots<=8 or a.threads<1 or not 1<=a.max_new_tokens<=512 or a.cuda_budget_gib<=0:p.error('invalid resource limits')
    a.depths=[4];a.mode='behavior';a.seed=CAL_SEED if a.stage=='calibration' else TEST_SEED
    protocol=dict(schema=SCHEMA,stage=a.stage,coefficient_semantics='relative message L2 dose',expected_root_seed=a.seed)
    if a.stage=='calibration':
        if a.selection:p.error('calibration cannot consume selection')
        arms=CAL_ARMS
    else:
        if not a.selection:p.error('test requires frozen selection file')
        s=json.loads(a.selection.read_text());arms=test_arms(s)
        for key in ('checkpoint','device','max_new_tokens'):
            if s.get(key)!=getattr(a,key):p.error('selection mismatch: '+key)
        protocol.update(expected_checkpoint_sha256=s['weight_sha256'],selection_sha256=digest(a.selection))
    if not a.run:print('DRY RUN',a.stage,'roots',a.roots,'arms',arms);return
    run(a,arms=arms,hook_factory=MatchedReader,protocol_extra=protocol)

if __name__=='__main__':main()
