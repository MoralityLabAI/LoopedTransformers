"""Exact finite two-block cross-depth schedule; integer dependency model only."""
import itertools, json, hashlib
from pathlib import Path

def advance(z,prev,r): return (7*z+3*prev+5*r)%31

def append(state,tok):
    state[0].append(tok)
    for r in range(1,len(state)):
        state[r].append(advance(state[r-1][-1],state[r][-1] if state[r] else 7+r,r))

def serial(tokens,depth):
    state=[[] for _ in range(depth+1)]
    for tok in tokens: append(state,tok)
    return state

def schedule(depth,overlap):
    finish={}; jobs=[]; draft_done=None
    for t in range(6):
        if t==3: draft_done=finish[2,1 if overlap else depth]+1
        for r in range(1,depth+1):
            available=0 if t<3 else draft_done
            f=max(finish.get((t-1,r),0),finish.get((t,r-1),available))+1
            finish[t,r]=f; jobs.append((f,t,r))
    return finish,jobs,draft_done

def staged(prefix,first,depth,second_override=None):
    base=serial(prefix,depth); state=[row.copy() for row in base]; p=len(prefix)
    shallow=base[1][-1]
    for tok in first: shallow=advance(tok,shallow,1)
    second=[(shallow//(3**i))%3 for i in range(3)] if second_override is None else list(second_override)
    toks=list(first)+second; finish,jobs,draft_done=schedule(depth,True)
    control,cjobs,cdraft=schedule(depth,False)
    state[0].extend(toks)
    for f,t,r in sorted(jobs):
        assert len(state[r])==p+t and len(state[r-1])>p+t
        state[r].append(advance(state[r-1][p+t],state[r][-1],r))
    assert state==serial(list(prefix)+toks,depth)
    assert state[1][p+2]==shallow
    a=0
    while a<6 and toks[a]==state[depth][p+a-1]%3: a+=1
    assert a>=1
    committed=toks[:a]; state=[row[:p+a] for row in state]
    while len(committed)<6:
        tok=state[depth][-1]%3; append(state,tok); committed.append(tok)
    truth=serial(prefix,depth); greedy=[]
    for _ in range(6):
        tok=truth[depth][-1]%3; append(truth,tok); greedy.append(tok)
    assert committed==greedy and state==truth
    # Detection when final-depth logits for the preceding accepted token arrive.
    # Same-tick completions are charged; later speculative jobs are cancelled.
    detect=finish[a-1,depth]; cdetect=control[a-1,depth]; repair=(6-a)*depth
    waste=sum(t>=a and f<=detect for f,t,r in jobs)
    cwaste=sum(t>=a and f<=cdetect for f,t,r in cjobs)
    return [list(prefix),list(first),second,a,finish[5,depth],control[5,depth],draft_done<finish[2,depth],detect+repair,cdetect+repair,waste,cwaste,int(draft_done<=detect),int(cdraft<=cdetect)]

def summary(rows):
    return dict(cases=len(rows),accepted_hist=[sum(r[3]==i for r in rows) for i in range(7)],ideal_ticks=sorted(set(r[4] for r in rows)),control_ideal_ticks=sorted(set(r[5] for r in rows)),overlap=sum(r[6] for r in rows),cancel_repair_ticks=sum(r[7] for r in rows),control_cancel_repair_ticks=sum(r[8] for r in rows),wasted_cells=sum(r[9] for r in rows),control_wasted_cells=sum(r[10] for r in rows),completed_drafts=sum(r[11] for r in rows),control_completed_drafts=sum(r[12] for r in rows),rows_sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest())

def run():
    groups={}; injected={}; raw={}
    for depth in (2,4,8):
        rows=[]; faults=[]
        for prefix in itertools.product(range(3),repeat=2):
            anchor=serial(prefix,depth)[depth][-1]%3
            for suffix in itertools.product(range(3),repeat=2):
                first=(anchor,*suffix); rows.append(staged(prefix,first,depth))
                for second in itertools.product(range(3),repeat=3): faults.append(staged(prefix,first,depth,second))
        groups[str(depth)]=rows; injected[str(depth)]=summary(faults); raw[str(depth)]=faults
        assert all(injected[str(depth)]['accepted_hist'][a]>0 for a in range(1,7))
    receipt=dict(experiment='LT-LOOPD-05-pipeline',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),fields=['prefix','block1','block2','accepted_prefix','ideal_ticks','control_ideal_ticks','draft_overlaps_verify','cancel_repair_ticks','control_cancel_repair_ticks','wasted_cells','control_wasted_cells','draft_completed','control_draft_completed'],cases=sum(map(len,groups.values())),groups=groups,injected=injected,injected_cases=sum(x['cases'] for x in injected.values()))
    Path('pipeline_receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
    Path('pipeline_injected_rows.json').write_text(json.dumps(raw,separators=(',',':'))+'\n')
    print(json.dumps(dict(shallow={d:summary(r) for d,r in groups.items()},injected=injected),indent=2))

if __name__=='__main__': run()
