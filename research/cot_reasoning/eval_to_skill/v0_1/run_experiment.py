"""Prepare, execute one frozen arm, or aggregate. No training/network paths."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import Card, compile_skill
from research.cot_reasoning.eval_to_skill.v0_1.checkpoint_backend import load_backend, exact_primitive, sha
REG = HERE / 'registration.json'
OUT = HERE / 'results'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def save(path, value):
    with path.open('x', encoding='utf8') as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write('\n')

def cards():
    return {c['name']: Card.from_dict(c) for c in read(HERE / 'cards.json')}

def make_questions(reg):
    spec = reg['sampling']
    rng = random.Random(spec['seed'])
    rows, labels, seen = [], {}, set()
    attempts = 0
    def boolean(depth, chain):
        if not depth:
            bit = rng.randrange(2)
            return str(bool(bit)), bit
        if not chain and rng.random() < .25:
            text, bit = boolean(depth - 1, False)
            return '(not ' + text + ')', 1 - bit
        left, a = boolean(depth - 1, chain)
        right, b = boolean(0 if chain else rng.randrange(depth), chain)
        op = ('and' if depth % 2 else 'or') if chain else rng.choice(('and', 'or'))
        return '(' + left + ' ' + op + ' ' + right + ')', int((a and b) if op == 'and' else (a or b))
    for family in reg['cards']:
        for stratum in spec['strata']:
            count = 0
            while count < spec['per_family_per_stratum']:
                attempts += 1
                if attempts > reg['budgets']['max_generation_attempts']:
                    raise RuntimeError('Generation budget')
                if family == 'boolean_expression':
                    depth = rng.randint(*spec['boolean_depths'][stratum])
                    text, target = boolean(depth, stratum == 'composition')
                    question = 'Evaluate: ' + text
                else:
                    n = rng.randint(*spec['parity_nodes'][stratum])
                    names = ['P' + str(i) for i in range(n)]
                    rng.shuffle(names)
                    values = [rng.randrange(2) for _ in names]
                    relations = []
                    for i in range(1, n):
                        p = i - 1 if stratum == 'composition' else rng.randrange(i)
                        a, b = names[p], names[i]
                        if rng.randrange(2): a, b = b, a
                        relations.append(a + (' = ' if values[p] == values[i] else ' != ') + b)
                    rng.shuffle(relations)
                    question = '\n'.join(['Anchor ' + names[0] + ' = ' + str(bool(values[0])).lower(), *relations, 'Query ' + names[-1]])
                    target = values[-1]
                digest = hashlib.sha256(question.encode()).hexdigest()
                if digest in seen: continue
                if len(question) > reg['budgets']['max_question_characters']:
                    raise ValueError('Generated question exceeds registered bound')
                seen.add(digest)
                ident = family + '-' + stratum + '-' + str(count)
                rows.append({'id': ident, 'family': family, 'stratum': stratum, 'question': question, 'question_sha256': digest})
                labels[ident] = 'true' if target else 'false'
                count += 1
    return rows, labels

def tests():
    suite = unittest.defaultTestLoader.discover(str(HERE), pattern='test_*.py')
    return unittest.TextTestRunner(verbosity=1).run(suite)

def prepare():
    reg = read(REG)
    result = tests()
    if not result.wasSuccessful(): raise RuntimeError('Regression tests failed')
    OUT.mkdir(exist_ok=False)
    inputs = [REG, HERE / 'cards.json', HERE / 'skill_engine.py', HERE / 'checkpoint_backend.py', HERE / 'run_experiment.py', *sorted(HERE.glob('test_*.py'))]
    pred = reg['predecessor']
    for field in ('config', 'source'):
        path = ROOT / pred[field]
        if sha(path) != pred[field + '_sha256']: raise ValueError('Predecessor drift')
        inputs.append(path)
    for arm in reg['arms']:
        if arm != 'exact':
            for extension in ('.pt', '.json'):
                inputs.append(ROOT / pred['checkpoints'] / (arm + extension))
    save(OUT / 'source_freeze.json', {str(p.relative_to(ROOT)): sha(p) for p in inputs})
    rows, labels = make_questions(reg)
    save(OUT / 'questions.json', rows)
    save(OUT / 'evaluator_labels.json', labels)
    save(OUT / 'compiled_skills.json', {name: compile_skill(card).manifest() for name, card in cards().items()})
    save(OUT / 'manifest.json', {'files': {p.name: sha(p) for p in OUT.iterdir() if p.is_file()},
         'questions': len(rows), 'unique_question_hashes': len({r['question_sha256'] for r in rows}),
         'regression_tests_passed': result.testsRun, 'official_data_read': False, 'optimizer_steps': 0})
    print(json.dumps({'prepared': len(rows), 'tests': result.testsRun}))

def verify():
    manifest = read(OUT / 'manifest.json')
    for relative, digest in read(OUT / 'source_freeze.json').items():
        if sha(ROOT / relative) != digest: raise ValueError('Source drift: ' + relative)
    for name, digest in manifest['files'].items():
        if sha(OUT / name) != digest: raise ValueError('Corpus drift: ' + name)
    return manifest

def elapsed():
    return sum(read(OUT / (arm + '.json'))['wall_seconds'] for arm in read(REG)['arms'] if (OUT / (arm + '.json')).exists())

def worker(arm):
    started = time.monotonic()
    manifest = verify()
    reg = read(REG)
    if arm not in reg['arms']: raise ValueError('Unregistered arm')
    index = reg['arms'].index(arm)
    if any(not (OUT / (a + '.json')).exists() for a in reg['arms'][:index]):
        raise ValueError('Registered arm order')
    if (OUT / (arm + '.json')).exists() or list(OUT.glob('*_failure.json')) or list(OUT.glob('*_timeout.json')):
        raise FileExistsError('Arm already attempted')
    deadline = started + max(0, reg['budgets']['max_wall_seconds'] - elapsed())
    records = []
    try:
        predict, backend = load_backend(arm, reg)
        skills = {name: compile_skill(card) for name, card in cards().items()}
        labels = read(OUT / 'evaluator_labels.json')
        for row in read(OUT / 'questions.json'):
            before = time.monotonic()
            output = skills[row['family']].run(row['question'], predict, deadline=deadline)
            # All scoring occurs after execution. No label or audit output enters run().
            trace_ok = all(t['applied'] == exact_primitive(t['op'], t['left'], t['right']) for t in output['trace'])
            records.append({'id': row['id'], 'family': row['family'], 'stratum': row['stratum'], **output,
                            'correct': output['answer'] == labels[row['id']], 'primitive_trace_exact': trace_ok,
                            'seconds': time.monotonic() - before})
        normal = skills['boolean_expression'].run('Evaluate: (not (not True))', predict, deadline=deadline)
        forced = skills['boolean_expression'].run('Evaluate: (not (not True))', predict, deadline=deadline, force_first=True)
        intervention = (forced['trace'][1]['left'] == forced['trace'][0]['applied'] and
                        forced['trace'][1]['left'] != normal['trace'][1]['left'])
        groups = {}
        for family in reg['cards']:
            for stratum in reg['sampling']['strata']:
                rs = [r for r in records if r['family'] == family and r['stratum'] == stratum]
                groups[family + '/' + stratum] = {'correct': sum(r['correct'] for r in rs), 'total': len(rs),
                                                 'primitive_traces_exact': sum(r['primitive_trace_exact'] for r in rs)}
        save(OUT / (arm + '.json'), {'status': 'completed', 'arm': arm, 'backend': backend, 'records': records,
             'correct': sum(r['correct'] for r in records), 'total': len(records), 'groups': groups,
             'primitive_traces_exact': sum(r['primitive_trace_exact'] for r in records),
             'intervention_enters_next_input': intervention, 'intervention': {'normal': normal, 'forced': forced},
             'wall_seconds': time.monotonic() - started, 'optimizer_steps': 0, 'manifest_sha256': sha(OUT / 'manifest.json')})
        print(json.dumps({'arm': arm, 'correct': sum(r['correct'] for r in records), 'total': len(records), 'seconds': time.monotonic() - started}))
    except Exception as exc:
        save(OUT / (arm + '_failure.json'), {'status': 'failed', 'arm': arm, 'error': str(exc), 'records': records,
             'wall_seconds': time.monotonic() - started, 'manifest_sha256': sha(OUT / 'manifest.json')})
        raise

def summarize():
    manifest = verify()
    reg = read(REG)
    runs = {a: read(OUT / (a + '.json')) for a in reg['arms']}
    count = manifest['questions']
    gates = {'regressions_passed': manifest['regression_tests_passed'] >= 13,
             'all_exact_answers_correct': runs['exact']['correct'] == count,
             'every_typed_seed_exact': all(runs[a]['correct'] == runs[a]['primitive_traces_exact'] == count for a in reg['arms'] if a.startswith('typed_cell')),
             'intervention_enters_next_input': all(r['intervention_enters_next_input'] for r in runs.values()),
             'within_execution_budget': elapsed() <= reg['budgets']['max_wall_seconds']}
    summary = {'status': 'PASS_MECHANISM_ONLY' if all(gates.values()) else 'FAIL_MECHANISM_GATE', 'gates': gates,
               'counts': {a: {k: r[k] for k in ('correct', 'total', 'primitive_traces_exact', 'wall_seconds')} for a, r in runs.items()},
               'wall_seconds': elapsed(), 'optimizer_steps': 0, 'paid_calls': 0, 'cloud_usd': 0,
               'manifest_sha256': sha(OUT / 'manifest.json'), 'result_hashes': {a: sha(OUT / (a + '.json')) for a in runs},
               'boundary': reg['claim'], 'not_claimed': reg['not_claimed']}
    save(OUT / 'summary.json', summary)
    print(json.dumps(summary))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=['prepare', 'run', '_worker', 'summary'])
    ap.add_argument('--arm')
    args = ap.parse_args()
    if args.stage == 'prepare': prepare()
    elif args.stage == 'summary': summarize()
    elif args.stage == '_worker': worker(args.arm)
    else:
        verify()
        if args.arm not in read(REG)['arms']:
            raise ValueError('Unregistered arm')
        remaining = read(REG)['budgets']['max_wall_seconds'] - elapsed()
        if remaining <= 0: raise RuntimeError('Experiment execution budget exhausted')
        with (OUT / (args.arm + '_stdout.log')).open('x') as out, (OUT / (args.arm + '_stderr.log')).open('x') as err:
            proc = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '_worker', '--arm', args.arm], stdout=out, stderr=err, cwd=ROOT)
            try:
                code = proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                save(OUT / (args.arm + '_timeout.json'), {'status': 'timeout', 'timeout_seconds': remaining})
                raise
        if code: raise RuntimeError('Arm failed; inspect preserved stderr and failure receipt')
        print((OUT / (args.arm + '_stdout.log')).read_text())

if __name__ == '__main__': main()
