"""Audit archived root scores and optionally the full deterministic receipt."""
import base64
import hashlib
import json
import lzma
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (11,23,47)
ARMS = ('persistent','closure','trajectory','reset')
KEYS = sorted(f'{n}/{d}/{m}' for n in (4,8,16,32) for d in (8,16,32,128) for m in (0,1))
SOURCE = '9d4f3607d12063424dec1c8d1bbe3f2f611a241e02c66c553c3e969c81150358'
PARENT = 'ae0b4581c0cd8261a9b149c5c20f7b98026e88874cac78c9b50a4c6c9d0eead8'
RECEIPT = 'd62fd9d87b7d0ca4aca2853196acce89c8abe6e27cb5994dc87626971af0eec9'
ARCHIVE = '4ca5f2f1e73167338f4fbc1a4b79328fc2c7d6473f3ffc2e1f415d5db2f8a9c0'
EXPECTED = {'persistent':(676,2084),'closure':(7,827),'trajectory':(2,718),'reset':(3072,3072)}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(path=None):
    assert sha((HERE/'experiment.py').read_bytes()) == SOURCE
    assert sha((HERE.parent/'trm_set_01/experiment.py').read_bytes()) == PARENT
    raw = lzma.decompress(base64.b64decode((HERE/'strict_final.xz.b64').read_bytes()))
    assert len(raw) == 12288 and sha(raw) == ARCHIVE and set(raw) <= {0,2,3}
    scores = {}; pos = 0
    for seed in SEEDS:
        for arm in ARMS:
            for k in KEYS:
                scores[seed,arm,k] = raw[pos:pos+32]; pos += 32
    assert pos == len(raw)
    for arm,expected in EXPECTED.items():
        a = [v for (_,name,_),xs in scores.items() if name==arm for v in xs]
        assert (sum(v&1 for v in a),sum(v>>1 for v in a)) == expected
        print(arm,len(a),expected)
    if path:
        data = Path(path).read_bytes(); assert sha(data) == RECEIPT
        r = json.loads(data)
        from experiment import split
        train,dev = split()
        assert r['train_roots'] == {str(n):[t[0] for t in ts] for n,ts in train.items()}
        assert r['dev_roots'] == {k:[t[0] for t in ts] for k,ts in dev.items()}
        count = 0
        for item in r['results']:
            for k,p in item['programs'].items():
                n,d,_ = map(int,k.split('/'))
                masks = [int(v,16) for v in p['trace_masks']]; errors = p['bit_errors']
                assert len(masks)==len(errors)==32
                assert all(0<=m<1<<d and d-m.bit_count()<=e<=2*n*d and (e==0)==(m==(1<<d)-1) for m,e in zip(masks,errors))
                actual = bytes(int(m==(1<<d)-1)+2*int(bool(m>>(d-1)&1)) for m in masks)
                assert actual == scores[item['seed'],item['arm'],k]
                assert p['strict']==sum(v&1 for v in actual) and p['final']==sum(v>>1 for v in actual)
                assert p['prefix_hits']==sum(m.bit_count() for m in masks)
                count += len(actual)
        assert count==12288
        print('Full receipt masks and endpoint scores verified:',count)


if __name__=='__main__':
    verify(sys.argv[1] if len(sys.argv)>1 else None)
