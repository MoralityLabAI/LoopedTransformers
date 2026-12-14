"""RFW-04H: resumable CPU-first RFW-04, owner-granted short CUDA workers.
No lease acquisition from any external resource manager is implied by this file.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import time
import uuid

import psutil
import torch
from torch.nn import functional as F

G = 1024**3
M = 1024**2
spec = importlib.util.spec_from_file_location('rfw04_gym', Path(__file__).resolve().parent.parent/'rfw04'/'gym.py')
gym = importlib.util.module_from_spec(spec); spec.loader.exec_module(gym)


def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def atomic_json(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n'); os.replace(tmp,p)


def atomic_torch(p, obj):
    p = Path(p); tmp = p.with_suffix(p.suffix+'.tmp'); torch.save(obj,tmp); os.replace(tmp,p)


def cpu_tree(obj):
    if isinstance(obj, torch.Tensor): return obj.detach().cpu()
    if isinstance(obj, dict): return {k:cpu_tree(v) for k,v in obj.items()}
    if isinstance(obj, list): return [cpu_tree(x) for x in obj]
    if isinstance(obj, tuple): return tuple(cpu_tree(x) for x in obj)
    return obj


def initial(fit, mode, phase, writer=None, dose=None):
    torch.manual_seed(fit if phase=='writer' else fit+500)
    model=gym.Writer('ridge',2) if phase=='writer' else gym.Editor()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    return dict(fit=fit,mode=mode,phase=phase,step=0,model=model.state_dict(),optimizer=opt.state_dict(),writer=writer,dose=dose,history=[])


def train(state, stop, batch, device):
    fit,mode,phase=state['fit'],state['mode'],state['phase']
    dev=torch.device(device)
    if phase=='writer':
        m=gym.Writer('ridge',2).to(dev); model=m
    else:
        m=gym.Writer('ridge',2).to(dev);m.load_state_dict(state['writer']);m.eval();m.requires_grad_(False)
        model=gym.Editor().to(dev)
    model.load_state_dict(state['model']);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=.003);opt.load_state_dict(copy.deepcopy(state['optimizer']))
    for step in range(state['step'],stop):
        h=gym.HORIZONS[step%3]
        if phase=='writer':
            z=gym.episode(200000+10000*fit+step,batch,dev);w=gym.prefix(m,z);f=gym.suffix(m,w,z,h)
            l=gym.old.loss(m.readout(f,z['q']),gym.labels(z,h))
            if mode=='retention': l=l+F.cross_entropy(gym.target_logits(m,f,gym.target_key(z)),z['orig'])
        else:
            z=gym.episode(4000000+10000*fit+step,batch,dev)
            l=gym.editor_loss(m,model,z,h,state['dose'],.1 if phase=='jepa' else 0.)
        if not torch.isfinite(l): raise RuntimeError('nonfinite loss')
        opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);opt.step()
    result=dict(state,step=stop,model=cpu_tree(model.state_dict()),optimizer=cpu_tree(opt.state_dict()))
    if not all(torch.isfinite(t).all() for t in result['model'].values()): raise RuntimeError('nonfinite parameters')
    return result


def train_group(states,stop,batch,device):
    return [train(state,stop,batch,device) for state in states]


def shadow_compare(ref,got):
    # Check optimizer moments as well as parameters; numeric smoke, not byte parity.
    errors=[]
    def walk(a,b):
        if isinstance(a,torch.Tensor):
            if not isinstance(b,torch.Tensor) or a.shape!=b.shape or a.dtype!=b.dtype or not torch.isfinite(b).all():return False
            errors.append(float((a-b).abs().max()) if a.numel() else 0.)
            return bool(torch.allclose(a,b,atol=2e-4,rtol=2e-3))
        if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(walk(a[k],b[k]) for k in a)
        if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(walk(x,y) for x,y in zip(a,b))
        return a==b
    ok=walk(ref,got)
    return ok,max(errors,default=0.)


def worker(args):
    torch.set_num_threads(1)
    if not os.environ.get('RFW04H_LEASE_ID') or not os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'):
        raise RuntimeError('direct worker launch forbidden; use owner-granted manager')
    if not torch.cuda.is_available() or '5080' not in torch.cuda.get_device_name(0): raise RuntimeError('expected visible RTX 5080')
    props=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(args.cap_mib*M/props.total_memory,1.),0)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.cuda.reset_peak_memory_stats(0)
    states=torch.load(args.job,map_location='cpu',weights_only=True)
    result=train_group(states,args.stop,args.batch,'cuda:0');torch.cuda.synchronize()
    peak=torch.cuda.max_memory_reserved(0)
    if peak>args.cap_mib*M: raise RuntimeError('PyTorch reserve cap exceeded')
    atomic_torch(args.result,dict(states=result,peak_reserved=peak,device=props.name,torch=str(torch.__version__)))


def gpu_snapshot(gpu_uuid):
    cmd=['nvidia-smi','-i',gpu_uuid,'--query-gpu=uuid,name,memory.free,memory.total','--format=csv,noheader,nounits']
    r=subprocess.run(cmd,capture_output=True,text=True,check=True,timeout=3)
    u,name,free,total=[x.strip() for x in r.stdout.strip().split(',')]
    if u!=gpu_uuid or '5080' not in name: raise RuntimeError('GPU UUID/model mismatch')
    return dict(uuid=u,name=name,free_mib=int(free),total_mib=int(total))


def valid_grant(g,run_id,gpu_uuid,now,seconds,cap_mib,previous=None):
    # Local owner-controlled files are a cooperative contract, not cryptographic admission.
    try:
        return (g['run_id']==run_id and g['gpu_uuid']==gpu_uuid and g['owner_approved'] is True
            and g['previous_lease_id']==previous and g['prior_release_verified'] is True and g['primary_ok'] is True
            and isinstance(g['lease_id'],str) and str(uuid.UUID(g['lease_id']))==g['lease_id']
            and g['not_before_unix']<=now and now+seconds+5<=g['expires_unix']
            and seconds<=g['max_seconds']<=30 and cap_mib<=g['max_reserved_mib']<=1024)
    except (KeyError,ValueError,TypeError): return False


class Manager:
    def __init__(self,args):
        self.a=args;self.start=time.monotonic();self.events=args.out/'leases.jsonl';self.disabled=False
        self.ledger=[json.loads(l) for l in self.events.read_text().splitlines()] if self.events.exists() else []
        self.reserved=[x for x in self.ledger if x['event']=='reserve']
        self.used=sum(x['seconds'] for x in self.reserved)
        self.next=max((x['unix']+10*x['seconds'] for x in self.reserved),default=0.)
        # An unreconciled crash or failed GPU worker requires owner review; CPU remains usable.
        ended={x['lease_id'] for x in self.ledger if x['event']=='finish' and x['status']=='accepted'}
        if any(x['lease_id'] not in ended for x in self.reserved): self.disabled=True
        self.qualified=set()  # first actual GPU writer group and editor group each session are CPU shadowed
    def log(self,rec):
        with self.events.open('a') as f: f.write(json.dumps(rec,sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
    def guard(self):
        if time.monotonic()-self.start>self.a.hours*3600: raise RuntimeError('wall budget; retain stage checkpoints')
        vm=psutil.virtual_memory();proc=psutil.Process()
        rss=proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:rss+=child.memory_info().rss
            except psutil.NoSuchProcess:pass
        if vm.available<self.a.min_ram_gib*G or rss>self.a.ram_gib*G: raise RuntimeError('RAM headroom/RSS guard; retain stage checkpoints')
    def previous(self):return self.reserved[-1]['lease_id'] if self.reserved else None
    def grant(self):
        a=self.a;now=time.time()
        if (not a.permit_dir or self.disabled or self.used+a.lease_seconds>1200 or now<self.next): return None
        if time.monotonic()-self.start+a.lease_seconds+5>a.hours*3600: return None
        used={x['lease_id'] for x in self.reserved}
        for p in sorted(a.permit_dir.glob('*.json')):
            try:g=json.loads(p.read_text())
            except (OSError,ValueError):continue
            if isinstance(g,dict) and g.get('lease_id') not in used and valid_grant(g,a.run_id,a.gpu_uuid,now,a.lease_seconds,a.cap_mib,self.previous()):return g
        return None
    def chunk(self,states,stop,batch):
        self.guard();a=self.a;g=self.grant()
        state=states[0]
        def record(results,backend,lease_id=None):
            for x in results:x['history']=x['history']+[dict(start=state['step'],stop=stop,backend=backend,lease_id=lease_id)]
            return results
        def cpu():return record(train_group(states,stop,batch,'cpu'),'cpu')
        if any(x['step']!=state['step'] or x['fit']!=state['fit'] for x in states):raise RuntimeError('unpaired group')
        if g is None:return cpu()
        try:fd=os.open(a.lease_lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:return cpu()
        lease=g['lease_id'];job=a.out/'gpu_job.pt';res=a.out/'gpu_result.pt';proc=None;reserved=False
        try:
            with os.fdopen(fd,'w') as f:f.write(json.dumps(dict(run_id=a.run_id,lease_id=lease,pid=os.getpid())))
            before=gpu_snapshot(a.gpu_uuid)
            if before['free_mib']<a.min_free_mib or not valid_grant(g,a.run_id,a.gpu_uuid,time.time(),a.lease_seconds,a.cap_mib,self.previous()):return cpu()
            atomic_torch(job,states);res.unlink(missing_ok=True)
            now=time.time()
            if not valid_grant(g,a.run_id,a.gpu_uuid,now,a.lease_seconds,a.cap_mib,self.previous()):return cpu()
            row=dict(event='reserve',lease_id=lease,unix=now,seconds=a.lease_seconds,before=before,fit=state['fit'],group=[x['mode']+'/'+x['phase'] for x in states],step=state['step'],stop=stop)
            self.log(row);self.reserved.append(row);reserved=True;self.used+=a.lease_seconds;self.next=now+10*a.lease_seconds
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu_uuid,RFW04H_LEASE_ID=lease)
            cmd=[sys.executable,str(Path(__file__).resolve()),'worker','--job',str(job),'--result',str(res),'--stop',str(stop),'--batch',str(batch),'--cap-mib',str(a.cap_mib)]
            start=time.monotonic()
            with (a.out/'gpu_worker.log').open('a') as log:
                proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    if time.monotonic()-start>=a.lease_seconds:raise TimeoutError('GPU lease expired')
                    self.guard();time.sleep(.10)
                if proc.returncode!=0:raise RuntimeError(f'GPU worker exit {proc.returncode}')
            duration=time.monotonic()-start
            if duration>a.lease_seconds:raise TimeoutError('GPU worker exceeded lease')
            result=torch.load(res,map_location='cpu',weights_only=True);candidate=result['states']
            if len(candidate)!=len(states) or any(c['step']!=stop or any(c[k]!=s[k] for k in ('fit','mode','phase','dose')) for c,s in zip(candidate,states)) or result['peak_reserved']>a.cap_mib*M:raise RuntimeError('invalid GPU result')
            after=gpu_snapshot(a.gpu_uuid)
            shadow=None
            kind=tuple(x['phase'] for x in states)
            if kind not in self.qualified:
                ref=train_group(states,stop,batch,'cpu')
                ok,shadow=shadow_compare(ref,candidate)
                if not ok:raise RuntimeError(f'CPU shadow mismatch {shadow}')
                self.qualified.add(kind)
            self.log(dict(event='finish',lease_id=lease,status='accepted',elapsed_s=duration,after=after,peak_reserved=result['peak_reserved'],cpu_shadow_max_abs=shadow,torch=result['torch']))
            return record(candidate,'cuda',lease)
        except BaseException as e:
            if proc is not None and proc.poll() is None:proc.kill();proc.wait()
            self.disabled=True
            self.log(dict(event='finish' if reserved else 'precheck_failure',lease_id=lease,status='gpu_disabled_owner_review',reason=str(e)))
            if not isinstance(e,Exception) or isinstance(e,InterruptedError):raise
            self.guard();return cpu()
        finally:
            # This removes only our local cooperative lock. It is NOT external release proof.
            # On failure retain lock for owner reconciliation rather than admit another GPU job.
            if not self.disabled:a.lease_lock.unlink(missing_ok=True)
            job.unlink(missing_ok=True);res.unlink(missing_ok=True)


def run(args):
    torch.set_num_threads(args.threads)
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    lock=out/'run.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    with os.fdopen(fd,'w') as f:f.write(str(os.getpid()))
    try:run_locked(args)
    finally:lock.unlink(missing_ok=True)


def run_locked(a):
    out=a.out;manager=Manager(a)
    fits=list(gym.FITS[:1] if a.smoke else gym.FITS);roots=2 if a.smoke else 64;n=4 if a.smoke else 16
    steps=2 if a.smoke else 192;es=2 if a.smoke else 128;batch=4 if a.smoke else 16
    config=dict(stage='smoke' if a.smoke else 'development',torch=torch.__version__,device='cpu-first-hybrid',fits=fits,roots=roots,n=n,writer_steps=steps,editor_steps=es,batch=batch,run_id=a.run_id,threads=a.threads,chunk=a.chunk,lease_seconds=a.lease_seconds,cap_mib=a.cap_mib,gpu_uuid=a.gpu_uuid,min_free_mib=a.min_free_mib,source_sha256=digest(__file__),gym_sha256=digest(gym.__file__),rfw02_sha256=digest(gym.old.__file__))
    c=out/'config.json'
    if c.exists():
        if json.loads(c.read_text())!=config:raise RuntimeError('resume config mismatch; use new output directory')
    else:atomic_json(c,config)
    completed=[];shards=[];schedule=[]
    for fit in fits:
        manager.guard()
        def phase_group(name,initial_states,total):
            p=out/f'{fit}_{name}_stage.pt'
            states=torch.load(p,map_location='cpu',weights_only=True) if p.exists() else initial_states
            if len(states)!=len(initial_states) or any(any(s[k]!=i[k] for k in ('fit','mode','phase','dose')) or not 0<=s['step']<=total for s,i in zip(states,initial_states)) or len({s['step'] for s in states})!=1:raise RuntimeError('stage group mismatch')
            while states[0]['step']<total:
                states=manager.chunk(states,min(total,states[0]['step']+a.chunk),batch);atomic_torch(p,states)
            history=states[0]['history']
            if any(x['history']!=history for x in states) or any(h['start']!=(0 if j==0 else history[j-1]['stop']) or h['stop']<=h['start'] or h['backend'] not in ('cpu','cuda') for j,h in enumerate(history)) or (history[-1]['stop'] if history else 0)!=total:raise RuntimeError('stage backend history mismatch')
            schedule.append(dict(fit=fit,group=name,sha256=digest(p),history=history))
            return states
        modes=('control','retention')
        writers=phase_group('writers',[initial(fit,mode,'writer') for mode in modes],steps)
        ws={s['mode']:s['model'] for s in writers}
        def writer(mode):
            m=gym.Writer('ridge',2);m.load_state_dict(ws[mode]);m.eval();m.requires_grad_(False);return m
        dosefile=out/f'{fit}_dose.json'
        if not dosefile.exists():
            m=writer('control')
            with torch.no_grad():
                ds=[]
                for j in range(2 if a.smoke else 16):
                    z=gym.episode(3000000+1000*fit+j,16,'cpu',True);t,p,x=gym.geometry(z);w=gym.prefix(m,z);ds.append(gym.donor(m,z,w,t,x)[2].norm(dim=(-2,-1)))
                dose=float(torch.cat(ds).median());assert dose>0;atomic_json(dosefile,dict(dose=dose))
        dose=json.loads(dosefile.read_text())['dose']
        editors=phase_group('editors',[initial(fit,mode,arm,ws[mode],dose) for mode in modes for arm in ('editor','jepa')],es)
        states={(s['mode'],s['phase']):s['model'] for s in editors}
        for mode in modes:
            manager.guard();m=writer(mode);eds={}
            for arm in ('editor','jepa'):
                ed=gym.Editor();ed.load_state_dict(states[mode,arm]);eds[arm]=ed.eval()
            ck=out/f'{fit}_{mode}.pt'
            ckstate=dict(writer=ws[mode],**{k:v.state_dict() for k,v in eds.items()})
            if not ck.exists():atomic_torch(ck,ckstate)
            else:
                old=torch.load(ck,map_location='cpu',weights_only=True)
                if not all(torch.equal(old[k][n],v) for k,sd in ckstate.items() for n,v in sd.items()):raise RuntimeError('final checkpoint differs from stage')
            for root in range(82000,82000+roots):
                manager.guard();shard=out/f'{fit}_{mode}_{root}.jsonl';shards.append(shard)
                if shard.exists():continue
                z=gym.episode(root,n,'cpu',True);tmp=shard.with_suffix('.tmp')
                with tmp.open('w') as f:
                    for h in gym.HORIZONS:
                        for row in gym.audit(m,eds,z,h,dose,root):f.write(json.dumps(dict(fit=fit,writer=mode,**row),sort_keys=True)+'\n')
                os.replace(tmp,shard)
            completed.append(dict(fit=fit,writer=mode,dose=dose,checkpoint=ck.name,sha256=digest(ck)))
            atomic_json(out/'meta.json',dict(config,completed=completed,confirmation_authorized=False))
    tmp=out/'rows.tmp'
    with tmp.open('wb') as f:
        for shard in shards:f.write(shard.read_bytes())
    os.replace(tmp,out/'rows.jsonl')
    atomic_json(out/'schedule.json',schedule)
    atomic_json(out/'meta.json',dict(config,completed=completed,confirmation_authorized=False,gpu_reserved_seconds=manager.used,elapsed_this_session_s=time.monotonic()-manager.start))
    print('COMPLETE grid; run pinned rfw04/report.py',flush=True)


def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    w=sub.add_parser('worker');w.add_argument('--job',type=Path,required=True);w.add_argument('--result',type=Path,required=True);w.add_argument('--stop',type=int,required=True);w.add_argument('--batch',type=int,required=True);w.add_argument('--cap-mib',type=int,required=True)
    r=sub.add_parser('run');r.add_argument('--out',type=Path,required=True);r.add_argument('--run-id',required=True);r.add_argument('--smoke',action='store_true');r.add_argument('--threads',type=int,default=1);r.add_argument('--chunk',type=int,default=4);r.add_argument('--hours',type=float,default=3.5);r.add_argument('--ram-gib',type=float,default=4.);r.add_argument('--min-ram-gib',type=float,default=4.);r.add_argument('--permit-dir',type=Path);r.add_argument('--gpu-uuid');r.add_argument('--lease-lock',type=Path);r.add_argument('--lease-seconds',type=int,default=20);r.add_argument('--cap-mib',type=int,default=512);r.add_argument('--min-free-mib',type=int,default=3072)
    a=p.parse_args()
    if a.cmd=='worker':
        if not 1<=a.cap_mib<=1024:raise SystemExit('invalid worker cap')
        worker(a);return
    if not (1<=a.threads<=4 and 1<=a.chunk<=8 and 0<a.hours<=3.5 and 0<a.ram_gib<=4 and a.min_ram_gib>=4 and 15<=a.lease_seconds<=30 and 1<=a.cap_mib<=1024 and a.min_free_mib>=3072):raise SystemExit('resource limits invalid')
    if a.permit_dir and (not a.permit_dir.is_dir() or not a.gpu_uuid or not a.gpu_uuid.startswith('GPU-') or not a.lease_lock):raise SystemExit('GPU requires owner permit directory, exact GPU UUID and shared lock path')
    def interrupted(signum,frame):raise KeyboardInterrupt('owner stop signal')
    signal.signal(signal.SIGTERM,interrupted)
    run(a)

if __name__=='__main__':main()
