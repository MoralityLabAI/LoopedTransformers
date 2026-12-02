"""Five controlled response-training recipes and historical symbolic decoder replays."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from research_gym.nocot_recurrence_01.adapters_bpd import _decoder_tree, _source_tree
from research_gym.nocot_recurrence_01.native_contract import tensor_state_hash
from .factorial import sweep


def graph_bank(native, n, seed, excluded):
    x, y, ids = native.verified_roots(n * 3, set(), seed)
    keep = []
    for i, key in enumerate(ids):
        graph = key.split(':')[0]
        if graph not in excluded:
            excluded.add(graph)
            keep.append(i)
        if len(keep) == n:
            break
    assert len(keep) == n
    return native.pack_prompt(x[keep]), y[keep], [ids[i] for i in keep]


def recover(native, base, path, recipe, seed):
    report = json.loads((path/'report.json').read_text())
    receipt = report['metadata']['checkpoints'][recipe]
    file = path/'checkpoints'/f'bpd_loop_slm_{recipe}_seed{seed}.pt'
    assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest() == receipt['file_sha256']
    data = torch.load(file, weights_only=True, map_location='cpu')
    model = copy.deepcopy(base)
    model.load_state_dict(data['state_dict'])
    assert tensor_state_hash(model) == receipt['tensor_state_sha256']
    return model.eval()


def train(native, base, teacher, x, y, recipe, budget, seed, calibration=None):
    # Cache the identical teacher computation in every recipe. No evaluation labels enter it.
    with torch.no_grad():
        hidden = torch.cat([teacher(torch.cat([a,b[:,:2]],1)).visit_outputs[-1][:,9:11].clone()
                            for a,b in zip(x.split(64),y.split(64),strict=True)])
    model = copy.deepcopy(base)
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    rng = torch.Generator().manual_seed(seed + 9)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed+107))
    count = 0
    treatment=recipe.removeprefix('gradient_') if recipe.startswith('gradient_') else None
    refreshes=[]
    hook=None
    for step in range(1200):
        if treatment and step % 400 == 0:
            if hook is not None:
                hook.remove()
            before=tensor_state_hash(model)
            bpd, _, stats=native.fit_bpd(model,x,calibration,32,seed+step)
            layer=model.blocks[0].mlp[2]
            wrapper=bpd.wrappers[native.SITE]
            v,u=wrapper.V.detach(),wrapper.U.detach()
            order=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True)
            gen=torch.Generator().manual_seed(seed+step+443)
            random=torch.randperm(v.shape[1],generator=gen)[:8]
            _,_,right=torch.linalg.svd(layer.weight.detach(),full_matrices=False)
            bases={'bpd':v[:,order[:8]],'shuffled':v[:,order.roll(len(order)//2)[:8]],
                   'random':v[:,random],'svd':right[:8].T,'dense':v[:,order[:8]]}
            basis=torch.linalg.qr(bases[treatment]).Q
            def project(grad, basis=basis):
                projected=(grad@basis)@basis.T
                return grad if treatment=='dense' else projected
            hook=layer.weight.register_hook(project)
            refreshes.append(dict(at=step,source_sha256=before,rank=8,
                displacement=stats['factor_displacement'],residual=stats['relative_weight_residual']))

        idx = torch.randint(len(x), (32,), generator=rng)
        prompt, hops = x[idx], y[idx]
        length = 3 if recipe == 'trace' else 1
        if recipe == 'compress' or treatment:
            length = 3 - step // 400
        # Compress the first explicit hop at each stage. Causal padding equalizes matrix shapes.
        labels = hops[:,3-length:]
        pad = prompt.new_full((len(idx),3-length), native.DELIMITER)
        tokens = torch.cat([prompt, labels[:,:-1], pad], 1)
        output = model(tokens)
        scores = output.logits[:,9:9+length]
        loss_tokens = F.cross_entropy(scores.flatten(0,1), labels.flatten(), reduction='none').view_as(labels)
        if budget == 'tokens':
            # Cycle the supervised response position evenly without exposing future answers.
            ce = loss_tokens[:,step % length].mean()
            count += len(idx)
        else:
            ce = loss_tokens.mean()
            count += len(idx)*length
        states = torch.stack([s[:,9] for s in output.visit_outputs[:2]],dim=1)
        target = hidden[perm[idx] if recipe == 'randomized' else idx]
        alignment = F.mse_loss(F.normalize(states,dim=-1), F.normalize(target,dim=-1))
        loss = ce + (8. if recipe in ('latent','randomized') else 0.) * alignment
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    if hook is not None:
        hook.remove()
    return model.eval(), {'training_gradient_arm':treatment,'factor_refreshes':refreshes,'updates':1200, 'batch':32, 'core_visits_per_update':3,
        'positions_per_example':12, 'supervised_response_tokens':count,
        'init_tensor_sha256':tensor_state_hash(base), 'teacher_sha256':tensor_state_hash(teacher),
        'teacher_cache': 'one 3-visit teacher-forced pass per training example, length 12',
        'compute_matching':'identical core forward/backward shapes; auxiliary reductions and token indexing differ'}


def run(args, native, lt):
    seed, recipe, budget = args.seed, args.recipe, args.budget
    teacher_seed=seed if seed in (151,163) else 151
    native_path = args.handoff/'captures'/'bpd_loop_slm'/f'seed-{teacher_seed}'
    torch.manual_seed(seed)
    base = native.load_decoder(lt)
    teacher = recover(native, base, native_path, 'trace_sft', teacher_seed)
    seen = set()
    raw,y,ids = native.verified_roots(2048, seen, native.ROOT_SEED)
    x = native.pack_prompt(raw)
    # Exclude all graph families from historical training, factor calibration and prior scoring.
    native.verified_roots(32, seen, native.ROOT_SEED+100000)
    native.verified_roots(32, seen, 2910001)
    excluded = {k.split(':')[0] for k in seen}
    cx, cy, cids = graph_bank(native, 64, 8200190, excluded)
    qx, qy, qids = graph_bank(native, 64, 8210190, excluded)
    ex, ey, eids = graph_bank(native, 64, 8220190, excluded)
    if budget == 'historical':
        model = teacher if recipe == 'trace' else recover(native, base, native_path,'final_only_sft',seed)
        metadata = {'source':'46890949274/15609037138', 'updates':1600}
    elif args.resume:
        saved = torch.load(args.resume/'student.pt', weights_only=True)
        model = copy.deepcopy(base)
        model.load_state_dict(saved['state_dict'])
        model.eval()
        metadata = saved['training']
        assert saved['recipe'] == recipe and saved['tensor_state_sha256'] == tensor_state_hash(model)
    else:
        model, metadata = train(native, base, teacher, x, y, recipe, budget, seed, cx)
    checkpoint = tensor_state_hash(model)
    args.out.mkdir(exist_ok=True,parents=True)
    if budget != 'historical':
        torch.save({'state_dict':model.state_dict(), 'recipe':recipe, 'training':metadata,
                    'tensor_state_sha256':checkpoint},args.out/'student.pt')
    with torch.no_grad():
        direct = model(qx).logits[:,-1].argmax(-1)
        explicit = native.complete(model,qx)[:,-1]
    dq = int((direct==qy[:,-1]).sum())
    tq = int((explicit==qy[:,-1]).sum())
    report = {'seed':seed,'recipe':recipe,'budget':budget,'sha256':checkpoint,'training':metadata,
        'train_bank_semantic_sha256':hashlib.sha256('\n'.join(ids).encode()).hexdigest(),
        'qualification':dict(direct=dq,trace=tq,n=64,chance=1/8,
            copy_query=int((qx[:,-1]==qy[:,-1]).sum()), passed_direct=dq>=32,passed_trace=tq>=32,
            roots=qids, targets=qy[:,-1].tolist(), direct_predictions=direct.tolist(),trace_predictions=explicit.tolist()),
        'factor_calibration_roots':cids,'rows':[], 'ncri':None,'ncki':None}
    # Trace qualification permits diagnostic direct/trace comparison of an otherwise floor-limited decoder.
    if max(dq,tq) >= 32:
        if budget == 'historical' and recipe == 'final':
            file = native_path/'checkpoints'/f'bpd_loop_slm_final_only_bpd_seed{seed}.pt'
            expected = json.loads((native_path/'report.json').read_text())['metadata']['checkpoints']['final_only_bpd']
            assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest() == expected['file_sha256']
            data = torch.load(file,weights_only=True)['state_dict']
            v,u = [data['target_model.'+native.SITE+'.'+p] for p in ('V','U')]
            report['factor_source'] = expected
        elif args.resume:
            saved = torch.load(args.resume/'factors.pt',weights_only=True)
            assert saved['source_tensor_sha256']==checkpoint
            v,u = saved['V'],saved['U']
            report['factor_source'] = {'recovered_from': '46983391451', 'source_tensor_sha256': checkpoint,
                'file_sha256':hashlib.file_digest((args.resume/'factors.pt').open('rb'),'sha256').hexdigest()}
            torch.save(saved,args.out/'factors.pt')
        else:
            bpd, _, fit = native.fit_bpd(model,x,cx,64,seed)
            wrapper = bpd.wrappers[native.SITE]
            v,u = wrapper.V.detach(), wrapper.U.detach()
            report['factor_source'] = {k:fit[k] for k in ('factor_displacement','relative_weight_residual','clean_parity_max_abs')}
            torch.save({'V':v,'U':u,'source_tensor_sha256':checkpoint},args.out/'factors.pt')
        roots = [(root,ex[i:i+1],int(ey[i,-1])) for i,root in enumerate(eids)]
        report['rows'],report['factors'] = sweep(model,roots,v,u,seed,trace=True)
    assert tensor_state_hash(model)==checkpoint
    (args.out/'capture.json').write_text(json.dumps(report))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('seed',type=int,choices=[151,163,179,191])
    p.add_argument('recipe',choices=['trace','final','compress','latent','randomized',*['gradient_'+a for a in ('dense','bpd','svd','random','shuffled')]])
    p.add_argument('budget',choices=['historical','compute','tokens'])
    p.add_argument('handoff',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--resume',type=Path)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    lt=Path('.deps/lt').resolve()
    with _source_tree(Path('.deps/bpd').resolve()), _decoder_tree(lt):
        from mechinterp.bpd.experiments.loop_reinforcement import decoder_pilot as native
        run(args,native,lt)


if __name__ == '__main__':
    main()
