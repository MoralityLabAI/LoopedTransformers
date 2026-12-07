"""LT-LOOPD-02: matched shallow/deep cache adapters on a trained toy teacher."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from gym import Adapter, Model, V, crop, teacher


def roots(n, split, seed, used):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        motif = tuple(rng.sample(range(V), 3))
        key = min(motif[i:] + motif[:i] for i in range(3))
        bucket = int(hashlib.sha256(bytes(key)).hexdigest(), 16) % 10
        if bucket not in split or key in used:
            continue
        used.add(key)
        out.append(list(motif))
    return out


def sequences(motifs, length):
    return torch.tensor(motifs).repeat(1, (length+2)//3)[:, :length]


def draft(model, cache, adapter, k, depth):
    return model.draft([cache[depth]], adapter, k)


@torch.no_grad()
def decode(model, prefix, n, adapter=None, depth=0, audit=False, force=None):
    logits, cache = model.full(prefix)
    result, accepted, proposed, calls, rounds = [], 0, 0, 0, 0
    pos_ok, pos_reach = [0]*3, [0]*3
    while len(result) < n:
        k = min(3, n-len(result))
        p = cache[0][0].size(2)
        if adapter is None:
            t = logits[:, -1].argmax(-1, keepdim=True)
            logits, cache = model.full(t, cache)
            result.append(t.item())
            calls += 1
            continue
        d = draft(model, cache, adapter, k, depth).argmax(-1)
        if force is not None and rounds == 0:
            assert force < k
            correct, _ = teacher(model, prefix, k)
            d = correct.clone()
            d[0, force] = (d[0, force]+1) % V
        l, c = model.full(d, cache)
        expected = torch.cat([logits[:, -1:], l[:, :-1]], 1).argmax(-1)
        a = 0
        for j in range(k):
            pos_reach[j] += 1
            if d[0, j] != expected[0, j]:
                break
            a += 1
            pos_ok[j] += 1
        if force is not None and rounds == 0:
            assert a == force, (a,force)
        accepted += a
        proposed += k
        calls += 1
        rounds += 1
        result.extend(d[0, :a].tolist())
        if a == k:
            logits, cache = l, c
        else:
            t = expected[:, a:a+1]
            result.append(t.item())
            logits, cache = model.full(t, crop(c, p+a))
            calls += 1
        if audit:
            fresh, kv = model.full(torch.cat([prefix, torch.tensor([result])], 1))
            torch.testing.assert_close(logits[:, -1], fresh[:, -1], atol=3e-5, rtol=3e-5)
            for pair, ref in zip(cache, kv):
                for x, y in zip(pair, ref):
                    torch.testing.assert_close(x, y, atol=3e-5, rtol=3e-5)
    return result, [accepted, proposed, calls, rounds, pos_ok, pos_reach]


def run():
    torch.set_num_threads(1)
    torch.manual_seed(20261208)
    used = set()
    pre = roots(2400, range(7), 101, used)
    fit = roots(384, [7,8], 102, used)
    dev = roots(24, [9], 103, used)
    model = Model()
    optim = torch.optim.AdamW(model.parameters(), lr=0.003)
    data = sequences(pre, 25)
    loss = []
    start = time.perf_counter()
    for i in range(250):
        x = data[torch.randint(len(data), (24,))]
        logits, _ = model.full(x[:, :-1])
        l = F.cross_entropy(logits.flatten(0,1), x[:,1:].flatten())
        optim.zero_grad(); l.backward(); optim.step()
        loss.append(l.item())
    model.eval().requires_grad_(False)
    state_hash = hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    groups = []
    for j, length in enumerate([6,10,14,15,19,23]):
        x = sequences(fit[j*64:(j+1)*64], length)
        with torch.no_grad():
            _, cache = model.full(x)
            y, p = teacher(model, x, 3)
        groups.append((cache, y, p))
    arms = [('shallow',0,False), ('deep',3,False), ('shuffled',0,True), ('untrained',0,False)]
    adapters, fit_losses = {}, {}
    for name, depth, shuffle in arms:
        torch.manual_seed(333)
        ad = Adapter()
        opt = torch.optim.AdamW(ad.parameters(), lr=0.01)
        losses = []
        for i in range(180 if name != 'untrained' else 0):
            cache, y, p = groups[i%len(groups)]
            if shuffle:
                y, p = y.roll(1,0), p.roll(1,0)
            q = draft(model, cache, ad, 3, depth).log_softmax(-1)
            l = (p-q.exp()).abs().sum(-1).mean()+0.1*F.kl_div(q,p,reduction='sum')/y.numel()+0.1*F.nll_loss(q.flatten(0,1), y.flatten())
            opt.zero_grad(); l.backward(); opt.step()
            losses.append(l.item())
        fit_losses[name] = [sum(losses[:6])/6,sum(losses[-6:])/6] if losses else []
        adapters[name] = ad.eval()
    rows = []
    for i,motif in enumerate(dev):
        length = 7+(i%12)
        x = sequences([motif], length)
        baseline,_ = decode(model,x,24)
        truth = sequences([motif], length+24)[0,length:].tolist()
        counts = []
        for name,depth,_ in arms:
            out,c = decode(model,x,24,adapters[name],depth,audit=True)
            assert out == baseline, (i,name)
            counts.append(c)
        for pos in range(3):
            out,_ = decode(model,x,24,adapters['shallow'],force=pos,audit=True)
            assert out == baseline, (i,pos)
        rows.append([i,motif,length,baseline,sum(a==b for a,b in zip(baseline,truth)),counts])
    samples = [sequences([m],7+(i%12)) for i,m in enumerate(dev)]
    timing_arms = [('baseline',None,0)]+[(n,adapters[n],d) for n,d,_ in arms]
    times = {n:[] for n,_,_ in timing_arms}
    for n,a,d in timing_arms:
        decode(model,samples[0],24,a,d)
    for rep in range(3):
        for n,a,d in timing_arms[rep:]+timing_arms[:rep]:
            t = time.perf_counter()
            for x,row in zip(samples,rows):
                out,_ = decode(model,x,24,a,d)
                assert out == row[3]
            times[n].append(time.perf_counter()-t)
    assert state_hash == hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    return dict(experiment='LT-LOOPD-02',torch=torch.__version__,seed=20261208,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=state_hash,
                pretrain_loss=[sum(loss[:10])/10,sum(loss[-10:])/10],adapter_losses=fit_losses,
                pretrain_roots=len(pre),fit_roots=len(fit),dev_roots=len(dev),
                arm_order=[a[0] for a in arms],row_fields=['root','motif','prefix_length','greedy_and_all_arm_tokens','truth_correct','counts'],
                count_fields=['accepted','proposed','verifier_calls','rounds','position_accept','position_reach'],
                parity_cases=len(dev)*len(arms),forced_position_cases=len(dev)*3,timing_seconds=times,
                elapsed_seconds=time.perf_counter()-start,rows=rows)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='trained_receipt.json');a=p.parse_args()
    r=run();Path(a.out).write_text(json.dumps(r,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
