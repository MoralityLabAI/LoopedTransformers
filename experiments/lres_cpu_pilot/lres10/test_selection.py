"""Synthetic receipt integrity and selection tests, not behavioral evidence."""
import json,tempfile
from pathlib import Path
from selection import SCHEMA,CAL_SEED,TEST_SEED,CAL_ARMS,digest,select,test_arms,summarize,dump

def fixture(d,stage,arms,choose=True,sel=None):
    d.mkdir();seed=CAL_SEED if stage=='calibration' else TEST_SEED
    roots=[{'root_id':f'pointer-{seed+i}'} for i in range(4)]
    protocol={'schema':SCHEMA,'stage':stage}
    if sel:protocol['selection_sha256']=digest(sel)
    m=dict(protocol=protocol,depths=[4],mode='behavior',cache=False,roots=roots,arms=arms,checkpoint='base',weight_sha256='a'*64,upstream='b'*40,transformers='5.24.0',device='cpu',max_new_tokens=128)
    dump(d/'manifest.json',m)
    dump(d/'parity.json',[dict(root=r['root_id'],same_top1=True,max_logit_delta=0.,relative_writer_delta=0.) for r in roots[:2]])
    rows=[]
    for i,r in enumerate(roots):
        for arm,dose in arms:
            correct=i<2 or (choose and arm=='post_scale' and dose==.25 and i==2)
            rows.append(dict(root=r['root_id'],arm=arm,beta=dose,depth=4,correct=correct,completed=True,repetition=False))
    rp=d/'records.jsonl';rp.write_text(''.join(json.dumps(r)+'\n' for r in rows));dump(d/'complete.json',dict(n=len(rows),records_sha256=digest(rp)))

def rejects(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('expected rejection')

def run():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);cal=p/'cal';fixture(cal,'calibration',CAL_ARMS);s=select(cal);assert s['selected']==['post_scale',.25];sp=p/'selection.json';dump(sp,s)
        test=p/'test';fixture(test,'test',test_arms(s),sel=sp);z=summarize(test,sp);assert z['metrics'][1]['rescues']==1 and z['metrics'][1]['losses']==0
        no=p/'no';fixture(no,'calibration',CAL_ARMS,False);assert select(no)['decision']=='stop-noop';rejects(lambda:test_arms(select(no)))
        rp=cal/'records.jsonl';old=rp.read_text();rp.write_text(old+'\n');rejects(lambda:select(cal));rp.write_text(old)
        lines=old.splitlines();lines[-1]=lines[0];rp.write_text('\n'.join(lines)+'\n');cp=cal/'complete.json';cp.write_text(json.dumps(dict(n=len(lines),records_sha256=digest(rp))));rejects(lambda:select(cal))
        sp.write_text(json.dumps(s)+'\n');rejects(lambda:summarize(test,sp))
        print('PASS: selection, independent test, no-op, tamper, duplicate-cell, selection hash checks')
if __name__=='__main__':run()
