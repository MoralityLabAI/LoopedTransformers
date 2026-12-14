"""Exposed-root follow-up: arm-specific wrong-value controls for read and gradient."""
import argparse
import json
from pathlib import Path
import torch
from transport import Writer, Adapter, world, advance, unit


@torch.no_grad()
def run(path):
    meta=json.loads((path/'meta.json').read_text())
    with (path/'wrong_controls.jsonl').open('w') as out:
        for f in meta['fits']:
            fit,dose=f['fit'],f['dose']; ck=torch.load(path/f'fit{fit}.pt',weights_only=True)
            model=Writer('ridge',2);model.load_state_dict(ck['writer']);model.eval()
            read=Adapter('read');read.load_state_dict(ck['read']);read.eval()
            for root in range(81000,81064):
                z=world(model,root);w,q,t,x,p=[z[k] for k in ['w','q','t','x','p']];i=torch.arange(len(q));idx=z['idx']
                def pred(w):return model.readout(w,q).argmax(-1)
                def suffix(w):return advance(model,w,z['k'][:,3:],z['v'][:,3:])
                b0=pred(w);b1=pred(suffix(w));wrong=z['wrong'];orig=z['orig'];desired=z['donor']
                grad=model.decode.weight[wrong]-model.decode.weight[b0[i,idx]]
                grad=torch.where(grad.norm(dim=-1,keepdim=True)>1e-8,grad,model.decode.weight[wrong])
                for arm,vec in [('gradient_wrong',grad),('read_wrong',read(w,t,wrong))]:
                    d=dose*unit(vec).unsqueeze(-1)*unit(x).unsqueeze(-2)
                    assert (d.norm(dim=(-2,-1))-dose).abs().max()<2e-5 and (d@p).abs().max()<2e-5
                    pred0=pred(w+d);pred1=pred(suffix(w+d))
                    for stage,b,pr,truth in [('immediate',b0,pred0,z['yp']),('suffix',b1,pred1,z['y'])]:
                        other=truth!=-100;other[i,idx]=False
                        lost=((b==truth)&other&(pr!=truth)).sum(-1);den=other.sum(-1)
                        flip=(b[i,idx]==orig)&(pr[i,idx]==desired)
                        for j in range(len(q)):
                            out.write(json.dumps(dict(fit=fit,root=root,case=j,arm=arm,stage=stage,flip=int(flip[j]),lost=int(lost[j]),den=int(den[j])),sort_keys=True)+'\n')
    rows=[json.loads(s) for s in (path/'rows.jsonl').open()]
    extra=[json.loads(s) for s in (path/'wrong_controls.jsonl').open()]
    assert len(extra)==3*64*16*2*2 and len({tuple(r[k] for k in ['fit','root','case','arm','stage']) for r in extra})==len(extra)
    rows+=extra; counts={}
    for r in rows:
        key=(r['root'],r['arm'],r['stage']); counts[key]=counts.get(key,0)+r['flip']
    result={}
    for arm in ['gradient','read']:
        controls=[arm+'_wrong','random1','random2']
        for stage in ['immediate','suffix']:
            target=[r for r in rows if r['arm']==arm and r['stage']==stage]; wrong=[r for r in rows if r['arm']==arm+'_wrong' and r['stage']==stage]
            effects=[(counts[root,arm,stage]-max(counts[root,c,stage] for c in controls))/48 for root in range(81000,81064)]
            result[f'{arm}_{stage}']=dict(wrong_flip=sum(r['flip'] for r in wrong)/len(wrong),root_macro_gain=sum(effects)/64,positive_roots=sum(x>0 for x in effects),collateral_by_fit={str(f):sum(r['lost'] for r in target if r['fit']==f)/sum(r['den'] for r in target if r['fit']==f) for f in [19,29,39]})
        matched={(r['fit'],r['root'],r['case']):r['flip'] for r in rows if r['arm']==arm and r['stage']=='immediate'}
        result[arm+'_both_stages']=sum(r['flip'] and matched[r['fit'],r['root'],r['case']] for r in rows if r['arm']==arm and r['stage']=='suffix')/3072
    (path/'posthoc.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('run'));torch.set_num_threads(1);run(p.parse_args().run)
