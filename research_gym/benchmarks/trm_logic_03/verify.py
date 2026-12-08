"""Recover the original receipts from the compact, lossless archives."""
import base64
import hashlib
import json
import lzma
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'trm_resume_01'))
from gym import OPS, apply, make_task  # noqa: E402

SEEDS = (11, 23, 47)
ARMS = (('tied48', 48, 3220), ('untied48', 48, 10276), ('untied26', 26, 3280))
MODES = ('1', '2', '4', 'a95', 'a99')
DEPTHS = (4, 8, 16, 32)
EXPECTED = '07db34b16ae26fad86d0ca038d028e8a752a2a41871cae143095419f01663a1e'
TIMING_EXPECTED = '2d24e1b33edada2e915a11d78da0f91dbe894f9885575dda6f9e1844a6c609c2'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode()


def unpack(name, size, expected):
    raw = lzma.decompress(base64.b64decode((HERE/name).read_bytes()))
    assert len(raw) == size and sha(raw) == expected
    return raw


def recover():
    raw = unpack('table.xz.b64', 80640, '78bd0b165a79ade9ef0eb7e1d7089fd5dfb1d30b6cced71bad83b67e2fe94865')
    ns = iter(struct.unpack('<1134I', unpack('timing.xz.b64', 4536, 'cc60b4569b8506debaafc46599be509c5b2d3abe4f72c9fc6eae6ebcec0e41b9')))
    roots = {str(d): list(range(500000+d*10000, 500064+d*10000)) for d in DEPTHS}
    truth = [apply(op, v, a) for op in OPS for v in range(16) for a in range(16)]
    assert sha((HERE/'experiment.py').read_bytes()) == '651e8f9acfa69a89e21f49f23f81297dc8038466f326d1d3464649c574e8db59'
    assert sha((HERE.parent/'trm_resume_01/gym.py').read_bytes()) == '8a2024722715437ce2d88775d359f3dfed74241300891e8f1747e10c4cf105ac'
    r = {'schema': 'trm-logic-03/v1', 'python': '3.13.5', 'torch': '2.10.0+cpu',
         'source_sha256': sha((HERE/'experiment.py').read_bytes()),
         'gym_sha256': sha((HERE.parent/'trm_resume_01/gym.py').read_bytes()),
         'prior_root_manifest': 'TRM-LOGIC-02 README at 1e9cd7f7be52cca95f1bb777dae88236cf60f3ed',
         'epochs': 300, 'roots': roots, 'results': [], 'confirmation_authorized': False}
    timing = []
    pos = checks = 0
    for seed in SEEDS:
        for model, width, params in ARMS:
            item = {'seed': seed, 'model': model, 'params': params, 'width': width,
                    'primitive': {}, 'program': {}}
            for mode in MODES:
                pred = [a ^ b for a, b in zip(raw[pos:pos+1280], truth)]
                pos += 1280
                assert len(pred) == 1280 and all(0 <= v < 16 for v in pred)
                if mode.startswith('a'):
                    loops = list(raw[pos:pos+1280])
                    pos += 1280
                else:
                    loops = [int(mode)]*1280
                assert len(loops) == 1280 and all(1 <= v <= 4 for v in loops)
                item['primitive'][mode] = {'predictions': pred, 'loops': loops,
                    'correct_by_op': [sum(pred[i] == truth[i] for i in range(j, j+256))
                                      for j in range(0, 1280, 256)]}
                for d in DEPTHS:
                    values, costs, exact = [], [], []
                    for root in roots[str(d)]:
                        v, program = make_task(root, d)
                        ref = v
                        out, correct, cost = [], [], 0
                        for op, a in program:
                            ix = OPS.index(op)*256 + v*16 + a
                            v, ref = pred[ix], apply(op, ref, a)
                            out.append(v)
                            correct.append(v == ref)
                            cost += loops[ix]
                        values.append(out)
                        exact.append(correct)
                        costs.append(cost)
                        checks += 1
                    item['program'][f'{d}/{mode}'] = {'final': sum(x[-1] for x in exact),
                        'trace': sum(all(x) for x in exact), 'loops': sum(costs),
                        'values': values, 'root_cost': costs}
            for batch in (64, 1280):
                for mode in ('4', 'a95', 'a99'):
                    timing.append({'seed': seed, 'model': model, 'batch': batch, 'mode': mode,
                                   'ns': [next(ns) for _ in range(21)]})
            r['results'].append(item)
    assert pos == len(raw) and checks == 11520 and next(ns, None) is None
    a, b = canonical(r), canonical(timing)
    assert sha(a) == EXPECTED and sha(b) == TIMING_EXPECTED
    return a, b


if __name__ == '__main__':
    a, b = recover()
    (HERE/'recovered_receipt.json').write_bytes(a)
    (HERE/'recovered_timing.json').write_bytes(b)
    if len(sys.argv) > 1:
        assert Path(sys.argv[1]).read_bytes() == a
    print('PASS: recovered both original receipts, 11,520 program outcomes, 1,134 timing samples')
