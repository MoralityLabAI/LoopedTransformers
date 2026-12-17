"""Audit archived per-root scores; optionally validate the full replay receipt."""
import base64
import hashlib
import json
import lzma
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (11, 23, 47)
KEYS = sorted(f'{n}/{d}/{m}' for n in (4,8,16,32) for d in (8,16,32) for m in (0,1))
SCORES_SHA = '9494ff5f44045d891c315783f03d36cccf9040e1d4b915d117124de7baddbac0'
SOURCE_SHA = 'ae0b4581c0cd8261a9b149c5c20f7b98026e88874cac78c9b50a4c6c9d0eead8'
RECEIPT_SHA = 'db5e9ef9b99d3df806ae0c2f7c74385f3bc6006083ba59a91aee853ee00f190b'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def recover():
    raw = lzma.decompress(base64.b64decode((HERE/'persistent_scores.xz.b64').read_bytes()))
    assert len(raw) == 13824 and sha(raw) == SCORES_SHA
    assert sha((HERE/'experiment.py').read_bytes()) == SOURCE_SHA
    it = iter(struct.iter_unpack('<IH',raw))
    scores = {}
    for seed in SEEDS:
        for model in ('persistent','reset'):
            for k in KEYS:
                n,d,_ = map(int,k.split('/'))
                a = [next(it) for _ in range(32)] if model == 'persistent' else [((1<<d)-1,0)]*32
                assert all(0 <= m < (1<<d) and 0 <= e <= 2*n*d and e >= d-m.bit_count() and (e==0)==(m==(1<<d)-1) for m,e in a)
                scores[seed,model,k] = a
    assert next(it,None) is None
    for model,expected in (('persistent',(551,1370,28999,151448)),('reset',(2304,2304,43008,0))):
        a = [(int(k.split('/')[1]),m,e) for (_,name,k),values in scores.items() if name==model for m,e in values]
        totals = (sum(m==(1<<d)-1 for d,m,e in a),sum(bool(m&(1<<(d-1))) for d,m,e in a),sum(m.bit_count() for d,m,e in a),sum(e for d,m,e in a))
        assert totals==expected, (model,totals,expected)
        print(model, len(a), totals)
    return scores


def check_receipt(path,scores):
    from experiment import splits,local
    raw = Path(path).read_bytes()
    assert sha(raw)==RECEIPT_SHA
    r = json.loads(raw)
    train,dev = splits()
    assert r['train_roots']=={str(n):[t[0] for t in ts] for n,ts in train.items()}
    assert r['dev_roots']=={k:[t[0] for t in ts] for k,ts in dev.items()}
    assert r['oracle_checks']==2048 and r['source_sha256']==SOURCE_SHA
    checked=steps=0
    truth=[list(local(a,b,o)) for o in range(8) for a in range(2) for b in range(2)]
    for item in r['results']:
        assert item['params']==482 and item['primitive_exact']==sum(a==b for a,b in zip(item['primitive_predictions'],truth))
        for k in KEYS:
            arm=item['arms'][k]
            n,d,_=map(int,k.split('/'))
            assert len(arm['predictions'])==32
            actual=[]
            for t,pred in zip(dev[k],arm['predictions']):
                assert len(pred)==d
                mask=errors=0
                for i,((a,b),(x,y)) in enumerate(zip(pred,t[2][1:])):
                    assert 0<=a<1<<n and 0<=b<1<<n
                    mask|=int((a,b)==(x,y))<<i
                    errors+=(a^x).bit_count()+(b^y).bit_count()
                    steps+=1
                actual.append((mask,errors))
            assert actual==scores[item['seed'],item['model'],k]
            assert arm['strict']==sum(m==(1<<d)-1 for m,e in actual)
            assert arm['final']==sum(bool(m&(1<<(d-1))) for m,e in actual)
            assert arm['prefix_hits']==sum(m.bit_count() for m,e in actual)
            assert arm['bit_errors']==sum(e for m,e in actual)
            checked+=len(actual)
    assert (checked,steps)==(4608,86016)
    print(f'PASS: {checked} root-fit outcomes and {steps} intermediate predictions verified')


if __name__=='__main__':
    s=recover()
    if len(sys.argv)>1:
        check_receipt(sys.argv[1],s)
