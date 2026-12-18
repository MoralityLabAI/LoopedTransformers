"""Verify the archived development receipt and recompute registered root contrasts."""
import base64
import gzip
import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = 'b94f3417a4cf8e8b266efde342b410e1f8ca3f3819e5e7f22541812f716ed08a'
KEYS = ('native', 'correct', 'wrong', 'independent', 'wrong_norm', 'independent_norm', 'zero')
raw = gzip.decompress(base64.b64decode((ROOT / 'smoke.json.gz.b64').read_bytes()))
assert hashlib.sha256(raw).hexdigest() == EXPECTED
r = json.loads(raw)
assert r['steps'] == 200 and r['roots'] == 64 and r['continuations'] == 8
assert r['seeds'] == [11, 23, 37] and r['parameters'] == 8641
assert sorted((x['seed'], x['arm']) for x in r['runs']) == sorted((s, a) for s in r['seeds'] for a in ('task', 'aligned', 'shuffled'))
for run in r['runs']:
    for key in KEYS:
        rows = run['scores'][key]
        assert len(rows) == 64 and all(len(row) == 8 and set(row) <= {0, 1} for row in rows)
        bits = run['scores'][key + '_bits']
        assert len(bits) == 64 and all(len(row) == 8 and all(0 <= b <= 1 and b * 8 == int(b * 8) for b in row) for row in bits)
        assert all(y == int(b == 1) for ys, bs in zip(rows, bits) for y, b in zip(ys, bs))
for arm in ('task', 'aligned', 'shuffled'):
    for key in KEYS:
        n = sum(sum(row) for x in r['runs'] if x['arm'] == arm for row in x['scores'][key])
        assert r['summary'][arm][key] == n / (3 * 64 * 8)

def count(arm, i):
    return sum(sum(x['scores']['correct'][i]) for x in r['runs'] if x['arm'] == arm)

primary = [count('aligned', i) - count('task', i) for i in range(64)]
sham = [count('shuffled', i) - count('task', i) for i in range(64)]
e = r['summary']['root_effects']
assert e == {'denominator': 24, 'primary_numerators': primary, 'sham_numerators': sham}
p = json.loads((ROOT / 'smoke.preflight.json').read_text())
assert len(p['pilot']) == 64 and not p['heldout_sealed']
for i, row in enumerate(p['pilot']):
    assert row['unit_id'] == str(i)
    assert Fraction(row['paired_effect']) == Fraction(primary[i], 24)
    assert list(map(Fraction, row['sham_effects'])) == [Fraction(sham[i], 24)]
g = json.loads((ROOT / 'gate.json').read_text())
assert g['statistical_gate'] == 'BLOCKED' and not g['confirmation_authorized']
assert g['mean_pilot_effect'] == sum(primary) / (64 * 24)
assert g['mechanistic_variation_floor'] == max(map(abs, sham)) / 24
print('Receipt integrity PASS: 9 fits, 32,256 binary outcomes, 64 root contrasts, preflight input and gate consistent.')
