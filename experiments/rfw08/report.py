"""RFW-08 audit and development-only EvalMath planning input."""
import argparse,json,statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
import torch
import gym,vm


def main(out,replay=False):
    meta=json.loads((out/'meta.json').read_text());smoke=meta['stage']=='smoke';fits=meta['fits'];n=meta['n'];assert not meta['confirmation_authorized']
    assert (fits,n,meta['roots'],meta['stress_roots'],meta['steps'],meta['train_roots'])==(([19],4,2,1,16,4) if smoke else ([19,29,39],16,64,32,512,96))
    roots={**{r:False for r in range(gym.DEV,gym.DEV+meta['roots'])},**{r:True for r in range(gym.STRESS,gym.STRESS+meta['stress_roots'])}}
    models={}
    for info in meta['completed']:
        ck=out/info['checkpoint'];assert gym.sha(ck)==info['sha256'];d=torch.load(ck,map_location='cpu',weights_only=True);m=gym.Tracker();c=gym.Consumer();m.load_state_dict(d['tracker']);c.load_state_dict(d['consumer']);m.eval();c.eval()
        table=torch.cartesian_prod(torch.arange(8),torch.arange(16),torch.arange(16))
        with torch.no_grad():v=c(table).argmax(-1)
        assert int((v==torch.tensor([vm.sem(*row) for row in table.tolist()])).sum())==info['consumer_correct']
        models[info['fit']]=(m,v.reshape(8,16,16).tolist())
    assert set(models)==set(fits)
    case_rows={};groups=defaultdict(list);case_metrics=defaultdict(list);keys=set()
    for line in (out/'cases.jsonl').open():
        c=json.loads(line);f,r,j=(c[k] for k in ('fit','root','case'));assert f in fits and r in roots and 0<=j<n and c['stress']==roots[r] and (f,r,j) not in case_rows
        assert c['length']==len(vm.program(r,roots[r])[1]) and 1<=c['peak']<=vm.N and 1<=c['neural_peak']<=vm.N
        assert c['overflow']=={str(k):int(c['peak']>k) for k in vm.CAPS} and c['neural_overflow']=={str(k):int(c['neural_peak']>k) for k in vm.CAPS}
        case_rows[f,r,j]=c;case_metrics[f,roots[r]].append(c)
    assert len(case_rows)==len(fits)*len(roots)*n
    for line in (out/'rows.jsonl').open():
        r=json.loads(line);f,z,j,pc=(r[k] for k in ('fit','root','case','pc'));k=(f,z,j,pc)
        assert k not in keys and (f,z,j) in case_rows and 1<=pc<=case_rows[f,z,j]['length'] and r['stress']==roots[z];keys.add(k)
        foot=set(r['foot']);assert foot==set(r['base_foot'])|set(r['edited_foot']) and r['route_diverged']==int(r['base_foot']!=r['edited_foot']) and r['guard_incorrect']==0
        assert set(r['arms'])==set(gym.ARMS) and r['guard_accepted']==r['arms']['learned']['exact'] and r['arms']['exact']['exact']==1 and r['arms']['exact']['unsafe']==0
        for a,x in r['arms'].items():
            p=set(x['mask']);assert len(p)==x['size'] and all(0<=v<vm.N for v in p) and x['exact']==int(p==foot) and x['miss']==len(foot-p) and x['extra']==len(p-foot) and x['unsafe'] in (0,1)
            if a.startswith('random'):assert len(p)==r['arms']['learned']['size']
        groups[f,z].append(r)
    assert len(keys)==sum(c['length'] for c in case_rows.values())
    if replay:
        for (f,z),rr in groups.items():
            m,table=models[f];a,b=gym.audit(m,table,z,n,roots[z],f)
            assert a==rr and b==[case_rows[f,z,j] for j in range(n)]
    def score(rr):
        div=[r for r in rr if r['route_diverged']];nrows=len(rr)
        def metrics(a,rs):
            return dict(n=len(rs),exact=sum(r['arms'][a]['exact'] for r in rs)/len(rs),unsafe=sum(r['arms'][a]['unsafe'] for r in rs)/len(rs),miss=sum(r['arms'][a]['miss'] for r in rs),extra=sum(r['arms'][a]['extra'] for r in rs)) if rs else None
        return dict(events=nrows,diverged=len(div),base_alias_events=sum(r['base_alias'] for r in rr),edited_alias_events=sum(r['edited_alias'] for r in rr),write_presence_diverged_events=sum(r['write_presence_diverged'] for r in rr),arms={a:metrics(a,rr) for a in gym.ARMS},diverged_arms={a:metrics(a,div) for a in gym.ARMS},neural_state_exact=sum(r['neural_exact'] for r in rr)/nrows,max_live=max(r['live'] for r in rr))
    def cscore(cc):return dict(programs=len(cc),neural_final=sum(c['neural_final'] for c in cc)/len(cc),overflow={str(k):sum(c['overflow'][str(k)] for c in cc)/len(cc) for k in vm.CAPS},neural_overflow={str(k):sum(c['neural_overflow'][str(k)] for c in cc)/len(cc) for k in vm.CAPS})
    summary={};perfit={};pilot=[];counts=[];gain=[];shams=('wrong_state','random1','random2')
    for stress in (False,True):
        tag='stress' if stress else 'dev';summary[tag]=dict(**score([r for (f,z),rr in groups.items() if roots[z]==stress for r in rr]),**cscore([c for (f,t),cc in case_metrics.items() if t==stress for c in cc]));perfit[tag]={str(f):dict(**score([r for (fit,z),rr in groups.items() if fit==f and roots[z]==stress for r in rr]),**cscore(case_metrics[f,stress])) for f in fits}
    for z in sorted(r for r,t in roots.items() if not t):
        rr=[r for f in fits for r in groups[f,z]];den=len(rr);c={a:sum(r['arms'][a]['exact'] for r in rr) for a in gym.ARMS};counts.append(dict(root=z,den=den,**c));v=[c[a] for a in shams]
        pilot.append(dict(unit_id=str(z),paired_effect=str(Fraction(c['learned']-max(v),den)),sham_effects=[str(Fraction(v[i]-v[j],den)) for i,j in ((0,1),(0,2),(1,2))]));gain.append((c['learned']-max(c[a] for a in ('base_only','pointer_only','literal')))/den)
    gate=dict(development_only=True,confirmation_authorized=False,complete_default_protocol=not smoke,learned_vs_strongest_simple_root_mean=statistics.mean(gain),gain_target=.05,exact_by_fit={f:x['arms']['learned']['exact'] for f,x in perfit['dev'].items()},overflow_cap8_by_fit={f:x['overflow']['8'] for f,x in perfit['dev'].items()},exact_target=.90,overflow_ceiling=.02,guard_incorrect=0)
    gate['engineering_pass']=not smoke and gate['learned_vs_strongest_simple_root_mean']>=.05 and all(v>=.90 for v in gate['exact_by_fit'].values()) and all(v<=.02 for v in gate['overflow_cap8_by_fit'].values())
    spec=dict(schema_version=1,experiment_id='RFW-08A-route-footprint-dev',independent_unit=f'program template root averaged over {len(fits)} fixed fits, {n} episodes per fit; steps correlated',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution=str(Fraction(1,len(fits)*n)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    for name,obj in [('summary',dict(rows=len(keys),cases=len(case_rows),full_replay=replay,summary=summary,per_fit=perfit,gate=gate)),('development_gate',gate),('pilot',spec),('root_counts',counts)]: (out/(name+'.json')).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    print(f'PASS: {len(keys)} events, {len(case_rows)} programs, complete paired masks/endpoint/cap/checkpoint audit; replay={replay}, smoke={smoke}');print(json.dumps(gate,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--replay',action='store_true');a=p.parse_args();torch.set_num_threads(1);main(a.run,a.replay)
