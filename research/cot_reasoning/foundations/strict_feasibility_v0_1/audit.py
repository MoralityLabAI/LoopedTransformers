"""Environment-side impossibility certificates, never an evaluated policy."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = Path('C:/projects/LoopedTransformers/.venv/intellect3-cache')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def enforced_givens(question, coords):
    """Mirror the pinned verifier's actual grid-line selection, including its limits."""
    lines, inside = [], False
    for line in question.split('\n'):
        if 'Current puzzle:' in line:
            inside = True
            continue
        elif inside and line.strip() and 'X' in line:
            lines.append(line.strip())
        elif inside and lines and line.strip() and 'X' not in line:
            inside = False
    result = {}
    for row, col in coords:
        if row < len(lines):
            tokens = lines[row].split()
            if col < len(tokens) and tokens[col] != 'X':
                try: result[(row, col)] = int(tokens[col])
                except ValueError: pass
    return result


def edges_from(constraints):
    result = []
    for a, b, sign in constraints:
        a, b = tuple(a), tuple(b)
        if sign == '<': result.append((a, b))
        elif sign == '>': result.append((b, a))
        else: raise ValueError('Unsupported inequality')
    return result


def find_witness(size, constraints, givens):
    """Bound propagation with explicit strict paths; no Latin-square search."""
    edges = edges_from(constraints)
    vertices = [(r, c) for r in range(size) for c in range(size)]
    lower = {v: givens.get(v, 1) for v in vertices}
    paths = {v: [v] for v in vertices}
    for _ in range(len(vertices) + 1):
        changed = False
        for a, b in edges:
            if lower[a] + 1 <= lower[b]: continue
            path = paths[a] + [b]
            if b in paths[a]:
                return {'kind': 'strict_cycle', 'path': path[path.index(b):]}
            lower[b], paths[b] = lower[a] + 1, path
            changed = True
            if lower[b] > givens.get(b, size):
                return {'kind': 'strict_path_exceeds_bounds', 'path': path}
        if not changed: return None
    raise AssertionError('Bound propagation did not converge')


def check_witness(size, constraints, givens, witness):
    """Independent direct edge/arithmetic check; no propagation or search."""
    path = [tuple(v) for v in witness['path']]
    if len(path) < 2 or any(not (0 <= r < size and 0 <= c < size) for r, c in path): return False
    required = set()
    for left, right, sign in constraints:
        if sign == '<': required.add((tuple(left), tuple(right)))
        elif sign == '>': required.add((tuple(right), tuple(left)))
    if any(pair not in required for pair in zip(path, path[1:])): return False
    if witness['kind'] == 'strict_cycle': return path[0] == path[-1]
    if witness['kind'] == 'strict_path_exceeds_bounds':
        return givens.get(path[0], 1) + len(path) - 1 > givens.get(path[-1], size)
    return False


def main():
    started = time.monotonic()
    import pyarrow.parquet as parquet
    protocol = json.loads((ROOT / 'configs/intellect3_logic_curriculum_v0_1.json').read_text())
    previous = json.loads((ROOT / 'data/audits/intellect3_logic_futoshiki_source_contradictions.json').read_text())
    dataset = CACHE / 'logic-train.parquet'
    verifier = CACHE / 'logic-env-36de2d0/logic_env/games/tasks/futoshiki/scripts/futoshiki_verifier.py'
    assert sha(dataset) == protocol['dataset']['sha256']
    assert sha(verifier) == previous['official_verifier']['sha256']
    # Materialize question text only for the Futoshiki family, not sealed ARC rows.
    table = parquet.read_table(dataset, columns=['question', 'info'])
    rows = []
    for index in range(table.num_rows):
        info = json.loads(table.column('info')[index].as_py())
        if info.get('task_name') != 'futoshiki': continue
        question = table.column('question')[index].as_py()
        digest = hashlib.sha256(('futoshiki\0' + question).encode()).hexdigest()
        rows.append({'index': index, 'question': question, 'hash': digest, 'info': info})
    grouped = {}
    for row in rows: grouped.setdefault(row['hash'], []).append(row)
    heldout, training = [], []
    target = max(1, round(len(rows) * protocol['split']['evaluation_fraction']))
    for digest in sorted(grouped):
        (heldout if len(heldout) < target else training).extend(grouped[digest])
    assert len(heldout) == 143
    assert not ({r['hash'] for r in heldout} & {r['hash'] for r in training})
    old_sat = json.loads((ROOT / 'data/audits/intellect3_logic_futoshiki_satisfiability.json').read_text())
    assert {r['index'] for r in heldout} == set(old_sat['satisfiable_source_indices'] + old_sat['unsatisfiable_source_indices'])
    certificates, no_certificate = [], []
    for row in sorted(heldout, key=lambda r: r['index']):
        game = json.loads(row['info']['game_data_str'])
        # answer and gpt_response fields are never accessed or emitted.
        metadata, text = game['metadata'], game['question']
        size, constraints = metadata['grid_size'], metadata['constraints']
        coords = metadata['prefilled_coords']
        assert all(0 <= r < size and 0 <= c < size for r, c in coords)
        assert all(0 <= r < size and 0 <= c < size for a, b, _ in constraints for r, c in (a, b))
        visible = re.findall(r'\((\d+),(\d+)\)\s*([<>])\s*\((\d+),(\d+)\)', row['question'])
        visible_constraints = [[[int(r1)-1, int(c1)-1], [int(r2)-1, int(c2)-1], sign]
                               for r1, c1, sign, r2, c2 in visible]
        assert set(edges_from(visible_constraints)) == set(edges_from(constraints))
        givens = enforced_givens(text, coords)
        witness = find_witness(size, constraints, givens)
        if witness is None:
            no_certificate.append(row['index'])
            continue
        assert check_witness(size, constraints, givens, witness)
        path = [tuple(v) for v in witness['path']]
        certificates.append({'source_index': row['index'], 'question_sha256': row['hash'],
                             'grid_size': size, 'witness': witness,
                             'path_minimum_start': givens.get(path[0], 1),
                             'path_maximum_end': givens.get(path[-1], size),
                             'strict_edges': len(path)-1,
                             'enforced_givens': [{'coord': list(k), 'value': v} for k, v in sorted(givens.items())],
                             'scoring_constraints': constraints,
                             'public_constraints_match_scoring_constraints': True,
                             'certificate_checked': True})
    result = {'schema': 'strict-feasibility-certificates-v0.1', 'date': '2026-09-12',
              'dataset_sha256': sha(dataset), 'verifier_sha256': sha(verifier),
              'audit_source_sha256': sha(__file__), 'protocol_sha256': sha(HERE / 'README.md'),
              'heldout_futoshiki_rows': len(heldout),
              'certified_impossible_rows': len(certificates),
              'rows_without_this_certificate': no_certificate,
              'remaining_rows_status': 'Unclassified by this incomplete certificate method, not necessarily satisfiable.',
              'strict_all_rows_reward_one_possible': False if certificates else None,
              'futoshiki_reward_upper_bound_from_certificates': (len(heldout) - len(certificates)) / len(heldout),
              'certificates': certificates, 'optimizer_steps': 0, 'policy_evaluations': 0,
              'arc_questions_selected': 0, 'official_gate_modified': False,
              'elapsed_seconds': time.monotonic() - started}
    with (HERE / 'certificates.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('certificates', 'rows_without_this_certificate')}, indent=2))


if __name__ == '__main__': main()
