"""Reproduce three preselected archive checks; timing is excluded."""
import importlib.util, json, torch
from pathlib import Path
import gzip,base64
spec=importlib.util.spec_from_file_location('tj04',Path(__file__).with_name('pilot.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
p=Path('receipt.json');raw=p.read_bytes() if p.exists() else gzip.decompress(base64.b64decode(Path('receipt.json.gz.b64').read_text()))
by={(x['seed'],x['arm'],x['step']):x for x in json.loads(raw)['rows']};panels={k:m.p.problem(v) for k,v in [('cal',m.CAL),('dev',m.DEV)]}
for arm in ['B','F','H']:
    for x in m.train(201,arm,panels):
        a={k:v for k,v in x.items() if k not in ('train_seconds','fit_seconds')};b={k:v for k,v in by[201,arm,x['step']].items() if k not in ('train_seconds','fit_seconds')};assert a==b,(arm,x['step'])
    print('PASS exact replay seed 201 arm',arm,'all six checkpoints, excluding timing')
