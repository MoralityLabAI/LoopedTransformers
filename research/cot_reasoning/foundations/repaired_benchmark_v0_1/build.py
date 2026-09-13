"""Build immutable row identities/proofs without emitting question text or answers."""
import hashlib
import json
from pathlib import Path
import time
from repair import classify, dual_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = Path('C:/projects/LoopedTransformers/.venv/intellect3-cache')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def split_hash(rows):
    digest = hashlib.sha256()
    for row in sorted(rows, key=lambda r: r['source_index']):
        digest.update(json.dumps({k: row[k] for k in ('source_index', 'task_name', 'question_hash')},
                                 sort_keys=True, separators=(',', ':')).encode())
        digest.update(b'\n')
    return digest.hexdigest()


def main():
    started = time.monotonic()
    import pyarrow.parquet as pq
    contract = read(ROOT / 'configs/intellect3_logic_curriculum_v0_1.json')
    split_reference = read(ROOT / 'configs/intellect3_logic_solver_tranche_v0_7.json')['split']
    dataset = CACHE / 'logic-train.parquet'
    assert sha(dataset) == contract['dataset']['sha256']
    audits = {
        'futoshiki': ROOT / 'data/audits/intellect3_logic_futoshiki_source_contradictions.json',
        'dyck_language_errors': ROOT / 'data/audits/intellect3_logic_dyck_language_errors_source_contradiction.json',
        'word_sorting_mistake': ROOT / 'data/audits/intellect3_logic_word_sorting_mistake_source_contradictions.json'}
    files = list(HERE.glob('*.py')) + [HERE / 'registration.json', HERE.parent / 'strict_feasibility_v0_1/audit.py',
                                      ROOT / 'configs/intellect3_logic_curriculum_v0_1.json']
    for path in audits.values():
        files.append(path)
        for name in ('official_verifier', 'official_generator'):
            record = read(path)[name]
            actual = CACHE / Path(record['path']).relative_to('.venv/intellect3-cache')
            assert sha(actual) == record['sha256']
            files.append(actual)
    previous_proof = read(HERE.parent / 'strict_feasibility_v0_1/certificates.json')
    assert sha(HERE.parent / 'strict_feasibility_v0_1/audit.py') == previous_proof['audit_source_sha256']
    out = HERE / 'results'
    out.mkdir(exist_ok=False)
    save(out / 'source_freeze.json', {str(p): sha(p) for p in files})
    table = pq.read_table(dataset, columns=['question', 'info'])
    manifest, proofs, by_task = [], {}, {}
    for index in range(table.num_rows):
        info = json.loads(table.column('info')[index].as_py())
        task = info.get('task_name') or info.get('task')
        text = table.column('question')[index].as_py()
        question_hash = hashlib.sha256((task + '\0' + text).encode()).hexdigest()
        # Other families (including ARC) are hashed only, never diagnostically inspected.
        proof = classify(task, text, json.loads(info['game_data_str'])) if task in audits else None
        identity = f'{task}:{question_hash}'
        if proof:
            if identity in proofs: assert proofs[identity] == proof
            proofs[identity] = proof
        row = {'source_index': index, 'task_name': task, 'question_hash': question_hash,
               'status': 'quarantined' if proof else 'eligible', 'proof_id': identity if proof else None}
        manifest.append(row)
        by_task.setdefault(task, {}).setdefault(question_hash, []).append(row)
    assert len(manifest) == contract['dataset']['rows'] and len(by_task) == 29
    for task, groups in by_task.items():
        target = max(1, round(sum(map(len, groups.values())) * contract['split']['evaluation_fraction']))
        selected = 0
        for digest in sorted(groups):
            split = 'evaluation' if selected < target else 'training'
            for row in groups[digest]: row['split'] = split
            if split == 'evaluation': selected += len(groups[digest])
    partitions = {s: [r for r in manifest if r['split'] == s] for s in ('training', 'evaluation')}
    hashes = {s: split_hash(rows) for s, rows in partitions.items()}
    for split in partitions: assert hashes[split] == split_reference[split + '_split_sha256']
    previous_ids = {c['source_index'] for c in previous_proof['certificates']}
    current_ids = {r['source_index'] for r in partitions['evaluation'] if r['task_name'] == 'futoshiki' and r['status'] == 'quarantined'}
    assert previous_ids == current_ids
    counts = {}
    for split, rows in partitions.items():
        for task in sorted(by_task):
            selected = [r for r in rows if r['task_name'] == task]
            counts[split + '/' + task] = {'raw': len(selected), 'retained': sum(r['status'] == 'eligible' for r in selected),
                                          'quarantined': sum(r['status'] == 'quarantined' for r in selected)}
            assert counts[split + '/' + task]['retained'] > 0
    save(out / 'manifest.json', manifest)
    save(out / 'proofs.json', proofs)
    save(out / 'summary.json', {'rows': len(manifest), 'tasks': len(by_task), 'counts': counts, 'split_sha256': hashes,
                               'model_forward_calls': 0, 'optimizer_steps': 0, 'official_verifier_modified': False,
                               'retained_rows_all_certified_valid': False, 'mastery_claim': False,
                               'exposed_families_require_fresh_validation': True,
                               'elapsed_seconds': time.monotonic()-started})
    # Incomplete evaluator must not manufacture results from maintenance alone.
    empty = dual_score(partitions['evaluation'], {})
    assert empty['raw']['reward'] is None and empty['repaired']['reward'] is None
    save(out / 'evaluation_not_run.json', empty)
    print(json.dumps({'rows': len(manifest), 'tasks': len(by_task),
                      'repair_counts': {k: v for k, v in counts.items() if v['quarantined']},
                      'model_forward_calls': 0, 'mastery_claim': False}, indent=2))


if __name__ == '__main__': main()
