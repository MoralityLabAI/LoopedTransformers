"""Verify the compact root archive against a full replay receipt."""
import base64
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = '20de4291e216c336e0a0aa3f743149bd2badde99b5cebb1b463fcab789f61fcd'


def verify(receipt_path):
    r = json.loads(Path(receipt_path).read_text())
    raw = zlib.decompress(base64.b64decode((HERE / 'root_outcomes.zlib.b64').read_bytes()))
    assert len(raw) == 7296 and hashlib.sha256(raw).hexdigest() == EXPECTED
    pos = 0
    arms = 0
    for item in r['results']:
        for d in (4, 8, 16):
            a = item['arms']
            fmt = '<64' + ('B' if d <= 8 else 'H')
            for mode, corruption in [('1', 'clean'), ('2', 'clean'), ('4', 'clean'), ('4', 'ignore')]:
                values = struct.unpack_from(fmt, raw, pos)
                pos += struct.calcsize(fmt)
                assert ','.join(format(x, 'x') for x in values) == a[f'{d}/{mode}/{corruption}']['trace_masks']
            costs = raw[pos:pos+64]
            pos += 64
            assert ','.join(map(str, costs)) == a[f'{d}/adaptive/clean']['loops']
            for mode, corruption in [('1', 'clean'), ('2', 'clean'), ('4', 'clean'), ('adaptive', 'clean'), ('4', 'ignore'), ('4', 'repair')]:
                arm = a[f'{d}/{mode}/{corruption}']
                values = [int(v, 16) for v in arm['trace_masks'].split(',')]
                counts = list(map(int, arm['loops'].split(',')))
                if mode == 'adaptive' or corruption == 'repair':
                    assert arm['trace_masks'] == a[f'{d}/4/clean']['trace_masks']
                if mode != 'adaptive':
                    assert counts == [int(mode) * (d + (d//2 if corruption == 'repair' else 0))] * 64
                assert arm['final'] == sum(bool(v & (1 << (d-1))) for v in values)
                assert arm['strict_trace'] == sum(v == (1 << d)-1 for v in values)
                assert arm['prefix_hits'] == sum(v.bit_count() for v in values)
                assert arm['total_loops'] == sum(counts)
                arms += 1
    assert pos == len(raw) and arms == 108
    print(f'PASS: {arms} arms, {arms*64} root-seed outcomes; archive SHA-256 {EXPECTED}')


if __name__ == '__main__':
    verify(sys.argv[1])
