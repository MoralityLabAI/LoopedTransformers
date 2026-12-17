"""Validate the public LMT-02 receipt and emit root-level worst-depth outcomes."""
import csv
import json
import math
import statistics as st
import sys

BUDGETS = ('128', '512', '2048', 'ema2048')
STREAMS = ('a', 'b')
ARMS = ('mean', 'robust', 'half')
LATENT = ('full', 'local', 'raw', 'aligned', 'diagonal', 'random')


def read(path):
    doc = json.load(open(path, encoding='utf-8'))
    rows = doc['roots']
    assert doc['study'] == 'LMT-02' and doc['dose'] == .01
    assert [r['seed'] for r in rows] == list(range(2200, 2224))
    for r in rows:
        assert set(r['spectral']) == set(STREAMS)
        assert set(r['latent']) == set(LATENT)
        assert len(r['eval_scale']) == 3 and min(r['eval_scale']) > 0
        for stream in STREAMS:
            assert set(r['spectral'][stream]) == set(BUDGETS)
            for b in BUDGETS:
                rec = r['spectral'][stream][b]
                assert set(rec['arms']) == set(ARMS)
                assert rec['gap'] >= -1e-10
                for a in ARMS:
                    arm = rec['arms'][a]
                    assert arm['op'] <= 1+1e-10
                    check(r, arm)
        for a in LATENT:
            arm = r['latent'][a]
            assert arm['fro'] <= 1+1e-10
            check(r, arm)
    return rows


def check(r, arm):
    for k in ('estimated_linear','eval_linear','eval_actual','eval_loss_after'):
        assert len(arm[k]) == 3 and all(math.isfinite(v) for v in arm[k])
    for base, after, scale, gain in zip(r['eval_base'], arm['eval_loss_after'], r['eval_scale'], arm['eval_actual']):
        assert abs((base-after)/(.01*scale)-gain) < 1e-12


def outcome(r, stream, budget, arm):
    return min(r['spectral'][stream][budget]['arms'][arm]['eval_actual'])


def write(rows, path):
    header = ['seed'] + [f'{b}_{s}_{a}' for b in BUDGETS for s in STREAMS for a in ARMS] + list(LATENT)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header)
        for r in rows:
            vals = [outcome(r,s,b,a) for b in BUDGETS for s in STREAMS for a in ARMS]
            vals += [min(r['latent'][a]['eval_actual']) for a in LATENT]
            writer.writerow([r['seed']] + [f'{v:.6f}' for v in vals])


def report(rows):
    for b in BUDGETS:
        values = {a:[st.mean(outcome(r,s,b,a) for s in STREAMS) for r in rows] for a in ARMS}
        print(b, {a:round(st.mean(v),6) for a,v in values.items()})
        for a in ('robust','half'):
            d=[x-y for x,y in zip(values[a],values['mean'])]
            print(a, 'mean increment', st.mean(d), 'root sd', st.stdev(d), 'positive roots', sum(x>0 for x in d))
        d=[abs(outcome(r,'a',b,'mean')-outcome(r,'b',b,'mean')) for r in rows]
        print('mean absolute sampling variation', st.mean(d))
    for a in LATENT:
        v=[min(r['latent'][a]['eval_actual']) for r in rows]
        d=[x-min(r['latent']['random']['eval_actual']) for x,r in zip(v,rows)]
        print(a, 'mean', st.mean(v), 'vs random', st.mean(d), 'positive roots', sum(x>0 for x in d))


if __name__ == '__main__':
    rows = read(sys.argv[1])
    write(rows,sys.argv[2])
    report(rows)
