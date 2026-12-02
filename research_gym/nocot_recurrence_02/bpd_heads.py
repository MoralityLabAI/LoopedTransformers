"""Recover the three mini task heads, two-slot router and delay-only RP03 companion."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import torch
from torch.nn import functional as F
from research_gym.nocot_recurrence_01 import adapters_bpd as old
from research_gym.nocot_recurrence_01.native_contract import tensor_state_hash
from mechinterp.bpd.components import TiedComponentLinear
from mechinterp.bpd.experiments.depth_steering_gym import ci_pilot
from mechinterp.bpd.experiments.inkling_routing import native_model as router


def worlds(name,seed):
    if name=='router':
        batch=router.make_batch(seed,64)
        return [(router.Batch(batch.bits[i:i+1],batch.query[i:i+1],batch.noise[i:i+1]),
                 int(batch.labels[i]),str((batch.bits[i].tolist(),int(batch.query[i])))) for i in range(64)]
    x,y=ci_pilot.cases(name,seed,64,'eval')
    return [(x[i:i+1],int(y[i,0]) if name=='storyworld' else y[i].tolist(),str(seed*100000+i*97)) for i in range(64)]


def predict(model,name,x,d,reset=False):
    if name=='router':
        model.loops=d
        hooks=[]
        if reset:
            def zero(_module,args):
                return (torch.zeros_like(args[0]),)
            hooks=[b.register_forward_pre_hook(zero) for b in (model.feedback,model.core)]
        try:
            return int(model(x)['logits'].argmax(-1))
        finally:
            for h in hooks:
                h.remove()
    emb=model.encode_inputs(x)
    h,l=model.init_states(1)
    for t in range(d):
        if reset and t:
            h,l=model.init_states(1)
        h,l=model.act_step(h,l,emb)
    logits=model.digit_logits(h)[:,:,:5 if name=='storyworld' else 4].argmax(-1)
    return int(logits[0,0]) if name=='storyworld' else logits[0].tolist()


def run(name,seed):
    gym='bpd_inkling_router' if name=='router' else 'bpd_trm_'+name
    folder=Path('handoff/captures')/gym/f'seed-{seed}'
    meta=json.loads((folder/'report.json').read_text())['metadata']
    path=folder/'checkpoints'/f'{gym}_seed{seed}.pt'
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==meta['checkpoint']['file_sha256']
    model=router.TinyCrossLoopRouter() if name=='router' else ci_pilot.init_model(seed)
    model.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
    model.eval().requires_grad_(False)
    digest=tensor_state_hash(model)
    assert digest==meta['checkpoint']['tensor_state_sha256']
    cal,qual,dev=[worlds(name,s) for s in (8843001,8843101,8843201)]
    depth=3 if name=='router' else 4
    constant=Counter(json.dumps(y) for _,y,_ in cal).most_common(1)[0][0]
    preds=[predict(model,name,x,depth) for x,_,_ in qual]
    score=sum(p==y for p,(_,y,_) in zip(preds,qual,strict=True))
    const=sum(json.dumps(y)==constant for _,y,_ in qual)
    report={'gym':gym,'seed':seed,'checkpoint_sha256':digest,'original':meta,
            'qualification':dict(n=64,correct=score,constant_correct=const,passed=score>=32 and score>=const+7,
                uniform_chance={'router':.5,'storyworld':.2,'arc_style':4**-16,'sudoku4':4**-6}[name],
                predictions=preds,targets=[y for _,y,_ in qual]),'rows':[]}
    if report['qualification']['passed']:
        layer=model.mix if name=='router' else model.layers[0].o_proj
        samples=[]
        hook=layer.register_forward_pre_hook(lambda _,args:samples.append(args[0].reshape(-1,layer.in_features)))
        for x,_,_ in cal:
            predict(model,name,x,depth)
        hook.remove()
        x=torch.cat(samples)
        bpd=TiedComponentLinear(layer,c=8)
        opt=torch.optim.Adam([bpd.V,bpd.U],lr=.001)
        rng=torch.Generator().manual_seed(seed)
        for _ in range(64):
            batch=x[torch.randint(len(x),(64,),generator=rng)]
            loss=F.mse_loss(batch@bpd.V@bpd.U,batch@layer.weight.T)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        v,u=bpd.V.detach(),bpd.U.detach()
        order=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True)
        top=order[:4]
        rand=torch.randperm(8,generator=rng)[:4]
        w=layer.weight.detach().clone()
        left,s,right=torch.linalg.svd(w,full_matrices=False)
        rw=(v@u).T
        weights={'dense':w,'sham':rw+(w-rw),'reset':w,'reconstruction':rw,
            'bpd_keep':(v[:,top]@u[top]).T,'bpd_ablate':w-(v[:,top]@u[top]).T,
            'random_keep':(v[:,rand]@u[rand]).T,'random_ablate':w-(v[:,rand]@u[rand]).T,
            'shuffled_keep':(v[:,order[-4:]]@u[order[-4:]]).T,'svd_keep':(left[:,:4]*s[:4])@right[:4]}
        report['factors']={'components':8,'rank':4,'site':'mix' if name=='router' else 'layers.0.o_proj',
            'relative_weight_residual':float((w-rw).norm()/w.norm()),'materialized_dense':True}
        torch.save({'V':v,'U':u,'source_tensor_sha256':digest},Path('capture')/(gym+'-factors.pt'))
        with torch.no_grad():
            counter=[]
            watched=model.writer if name=='router' else model.layers[0]
            hook=watched.register_forward_hook(lambda *_:counter.append(1))
            for arm,weight in weights.items():
                layer.weight.copy_(weight)
                for i,(x,y,cluster) in enumerate(dev):
                    for d in (1,2,3,4,6,8,16):
                        counter.clear()
                        t=time.perf_counter()
                        p=predict(model,name,x,d,arm=='reset')
                        elapsed=(time.perf_counter()-t)*1000
                        assert len(counter)==d*(1 if name=='router' else 2)
                        report['rows'].append(dict(root=f'{cluster}/{i}',cluster=cluster,depth=d,arm=arm,target=y,
                            prediction=p,correct=p==y,visits=len(counter),generated_tokens=0,latency_ms=elapsed,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            layer.weight.copy_(w)
            hook.remove()
    assert tensor_state_hash(model)==digest
    Path('capture',gym+'.json').write_text(json.dumps(report))


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    seed=int(sys.argv[1])
    for name in ('router','storyworld','sudoku4','arc_style'):
        run(name,seed)
    if seed==151:
        result=old.run(dict(gym='bpd_ncg02',bpd_root='.deps/bpd',depths=[1,2,3,4,6,8,12],
            eval_cases=64,eval_stream=834501))
        Path('capture/delay.json').write_text(json.dumps(result))
