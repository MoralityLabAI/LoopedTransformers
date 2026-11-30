"""Independent receipt qualification; no fitting or test-set selection."""
import argparse, hashlib, json
from pathlib import Path
import memory as m

def qualify(base):
    x=json.loads((base/'memory.json').read_text()); rows=0; accepted=0; edges=0
    worlds=[m.environment(114000+i) for i in range(48)]
    for name,rs in x['test'].items():
        for r in rs:
            table,s,g=worlds[r['root']][r['episode']];assert (s,g)==(r['start'],r['goal']);assert r['queries']<=m.BUDGET
            assert r['queries']==sum(r['stats'].get(k,0) for k in ('audit','discover','verify'))
            assert r['success']==(r['path'] is not None)
            if r['success']:
                for a in r['path']:assert 0<=a<m.A;s=int(table[s,a]);edges+=1
                assert s==g;accepted+=1
            rows+=1
    train=0;events=0;path_edges=0;roots=set();seen=set();worlds={i:m.environment(i) for i in range(112000,112032)}
    for l in (base/'train_rollouts.jsonl').read_text().splitlines():
        r=json.loads(l);seed=r['root_seed'];assert seed in worlds;roots.add(seed);key=(seed,r['episode']);assert key not in seen;seen.add(key)
        table,s,g=worlds[seed][r['episode']];assert (s,g)==(r['start'],r['goal']);assert hashlib.sha256(table.tobytes()).hexdigest()==r['snapshot_sha256'];observed={}
        for e in r['events']:
            if e['kind']=='query':
                k=(e['state'],e['action']);assert int(table[k])==e['observed'] and k not in observed;observed[k]=e['observed'];events+=1
        assert len(observed)==r['live_queries']<=m.BUDGET
        for a in r['verified_path']:
            assert (s,a) in observed;s=observed[s,a];path_edges+=1
        assert s==g;train+=1
    assert train==x['train_rollouts']
    return {'test_arm_episode_receipts':rows,'accepted_test_plans_independently_replayed':accepted,'test_path_edges':edges,'training_rollouts':train,'training_roots':len(roots),'training_query_events':events,'training_path_edges':path_edges,'train_seed_range':[112000,112031],'validation_seed_range':[113000,113015],'test_seed_range':[114000,114047],'all_checks_passed':True}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);a=p.parse_args();v=qualify(a.base);(a.base/'qualification.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
