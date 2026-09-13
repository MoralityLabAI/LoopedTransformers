"""Frozen, CPU-only internal activation interventions. No optimizer or cloud path."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
PREVIOUS = ROOT / 'research/cot_reasoning/eval_to_skill/v0_1'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def question(template, bit):
    literal = ('False', 'True')[bit]
    if template == 'double_not': return 'Evaluate: not (not (' + literal + '))'
    if template == 'four_not': return 'Evaluate: not (not (not (not (' + literal + '))))'
    if template == 'and_then_not': return 'Evaluate: not (' + literal + ' and True)'
    if template == 'or_then_not': return 'Evaluate: not (' + literal + ' or False)'
    flips = template.removeprefix('parity_')
    if not template.startswith('parity_') or set(flips) - {'0', '1'}:
        raise ValueError('Unknown template')
    return '\n'.join(['Anchor P0 = ' + ('true' if bit else 'false')]
                     + [f'P{i} {"!=" if flip == "1" else "="} P{i+1}' for i, flip in enumerate(flips)]
                     + [f'Query P{len(flips)}'])


def expected(template, bit):
    if template in ('double_not', 'four_not'): return bit
    if template in ('and_then_not', 'or_then_not'): return 1 - bit
    return (bit + template.removeprefix('parity_').count('1')) % 2


def patch_tensor(before, donor, arm, rng_seed):
    import torch
    after = before.clone()
    if arm == 'sham': return after
    if arm in ('full', 'late_full'): return donor.clone()
    kind, slot_text = arm.split('_')
    slot = int(slot_text)
    difference = donor[:, slot, :] - before[:, slot, :]
    if kind == 'slot':
        after[:, slot, :] = donor[:, slot, :]
    elif kind == 'random':
        generator = torch.Generator(device='cpu').manual_seed(rng_seed)
        direction = torch.randn(difference.shape, generator=generator, dtype=before.dtype)
        direction *= difference.norm() / direction.norm().clamp_min(1e-12)
        after[:, slot, :] += direction
    else:
        raise ValueError(arm)
    return after


class Runner:
    def __init__(self, model, deadline):
        self.model, self.deadline = model, deadline
        self.sites = {'post_attention': model.encoder.layers[0].norm1,
                      'encoder_output': model.encoder}

    def run(self, skill, text, *, site=None, arm=None, donor=None, rng_seed=0):
        import torch
        from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import features, State, Instruction
        captures, logits, intervention = [], [], {}

        def predict(op, left, right):
            if time.monotonic() >= self.deadline: raise TimeoutError('Worker deadline')
            index = len(logits)
            target = 1 if arm == 'late_full' else 0
            state = State(left, 0, 0) if op == 'not' else State(left, right, {'and': 0, 'or': 1, 'xor': 2}[op])
            instruction = Instruction(7 if op == 'not' else 3, 0, 0)
            capture, handles = {}, []

            def hook_for(name):
                def hook(module, inputs, output):
                    if index == target and name == site:
                        intervention['before'] = output.detach().clone()
                        output = patch_tensor(output, donor, arm, rng_seed)
                        intervention['after'] = output.detach().clone()
                    capture[name] = output.detach().clone()
                    return output
                return hook

            try:
                for name, module in self.sites.items():
                    handles.append(module.register_forward_hook(hook_for(name)))
                with torch.no_grad():
                    output = self.model(features([(state, instruction)]))
                if set(capture) != set(self.sites): raise AssertionError('Capture hook bypassed')
                if index == target and site:
                    intervention['encoder_output'] = capture['encoder_output'].clone()
                if index < 2: captures.append(capture)
                logits.append(output[0, :2].tolist())
                return int(output[0].argmax())
            finally:
                for handle in handles: handle.remove()

        result = skill.run(text, predict, deadline=self.deadline)
        result['logits'] = logits
        return result, captures, intervention


def freeze():
    previous = read(PREVIOUS / 'results/source_freeze.json')
    for relative, digest in previous.items():
        if sha(ROOT / relative) != digest: raise ValueError('Predecessor source drift: ' + relative)
    paths = list(HERE.glob('*.py')) + [HERE / 'registration.json', HERE / 'README.md']
    manifest = dict(previous)
    for path in paths: manifest[path.relative_to(ROOT).as_posix()] = sha(path)
    out = HERE / 'results'
    out.mkdir(exist_ok=False)
    save(out / 'source_freeze.json', manifest)
    reg = read(HERE / 'registration.json')
    save(out / 'questions.json', [{'template': t, 'bit': b, 'question': question(t, b)}
                                 for t in reg['templates'] for b in reg['recipient_bits']])
    print('Sources and public questions frozen; no model execution.')


def worker():
    started = time.monotonic()
    reg = read(HERE / 'registration.json')
    deadline = started + reg['budgets']['worker_wall_seconds']
    out = HERE / 'results'
    if not (out / 'launch.json').exists(): raise RuntimeError('Use the bounded parent launcher')
    save(out / 'worker_started.json', {'one_shot': True})
    for relative, digest in read(out / 'source_freeze.json').items():
        if sha(ROOT / relative) != digest: raise ValueError('Frozen source drift: ' + relative)
    import torch
    from research_gym.benchmarks.verified_reasoning_rollout_v0_6 import Cell, State, Instruction, features
    from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import Card, compile_skill
    from research.cot_reasoning.eval_to_skill.v0_1.checkpoint_backend import load_backend, exact_primitive
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)  # Ensures inner norm1 hooks execute.
    cards = read(PREVIOUS / 'cards.json')
    skills = {c['name']: compile_skill(Card.from_dict(c)) for c in cards}
    previous = read(PREVIOUS / 'registration.json')
    config = read(ROOT / previous['predecessor']['config'])
    cases = read(out / 'questions.json')
    assert cases == [{'template': t, 'bit': b, 'question': question(t, b)}
                     for t in reg['templates'] for b in reg['recipient_bits']]
    summary = {'status': 'INCOMPLETE', 'seeds': [], 'torch': torch.__version__, 'cpu_threads': 1,
               'optimizer_steps': 0, 'paid_calls': 0}
    for seed in reg['seeds']:
        # Reuse the predecessor's hash/lineage validation before loading instrumentation model.
        original_predict, metadata = load_backend(f'typed_cell_seed{seed}', previous)
        ckpt = torch.load(ROOT / previous['predecessor']['checkpoints'] / f'typed_cell_seed{seed}.pt',
                          map_location='cpu', weights_only=True)
        model = Cell(config['model'], 'typed_cell')
        model.load_state_dict(ckpt['state_dict'], strict=True)
        model.eval()
        runner = Runner(model, deadline)
        bank = {'head_weight': model.head.weight.detach().clone(),
                'head_bias': model.head.bias.detach().clone(), 'baseline': {}, 'trials': {}}
        baseline = {}
        max_fastpath_difference = 0.0
        for case in cases:
            template, bit = case['template'], case['bit']
            key = f'{template}:{bit}'
            skill = skills['anchored_parity_tree' if template.startswith('parity_') else 'boolean_expression']
            result, captures, _ = runner.run(skill, case['question'])
            assert result['answer'] == ('true' if expected(template, bit) else 'false')
            for step, recorded_logits in zip(result['trace'], result['logits']):
                assert step['proposed'] == step['applied'] == exact_primitive(step['op'], step['left'], step['right'])
                assert original_predict(step['op'], step['left'], step['right']) == step['proposed']
                op, left, right = step['op'], step['left'], step['right']
                state = State(left, 0, 0) if op == 'not' else State(left, right, {'and': 0, 'or': 1, 'xor': 2}[op])
                rows = features([(state, Instruction(7 if op == 'not' else 3, 0, 0))])
                torch.backends.mha.set_fastpath_enabled(True)
                try:
                    with torch.no_grad(): fast = model(rows)[0, :2]
                finally:
                    torch.backends.mha.set_fastpath_enabled(False)
                recorded = torch.tensor(recorded_logits)
                assert torch.allclose(fast, recorded, atol=2e-5, rtol=2e-5)
                max_fastpath_difference = max(max_fastpath_difference, float((fast - recorded).abs().max()))
            baseline[key] = result
            bank['baseline'][key] = captures
        save(out / f'baseline_seed{seed}.json', baseline)
        counts = {}
        rows = 0
        with (out / f'trials_seed{seed}.jsonl').open('x', encoding='utf-8') as stream:
            for case_index, case in enumerate(cases):
                template, bit = case['template'], case['bit']
                key, donor_key = f'{template}:{bit}', f'{template}:{1-bit}'
                skill = skills['anchored_parity_tree' if template.startswith('parity_') else 'boolean_expression']
                for site in reg['sites']:
                    for arm in reg['arms_per_site']:
                        target = 1 if arm == 'late_full' else 0
                        donor = bank['baseline'][donor_key][target][site]
                        rng_seed = reg['random_seed'] + seed * 10000 + case_index * 100 + target
                        result, _, tensors = runner.run(skill, case['question'], site=site, arm=arm,
                                                        donor=donor, rng_seed=rng_seed)
                        assert tensors and all(not m._forward_hooks for m in runner.sites.values())
                        source = baseline[key]
                        donor_result = baseline[donor_key]
                        delta = tensors['after'] - tensors['before']
                        first_transfer = result['trace'][0]['applied'] == donor_result['trace'][0]['applied']
                        final_transfer = result['answer'] == donor_result['answer']
                        if arm == 'sham':
                            assert result['trace'] == source['trace'] and result['answer'] == source['answer']
                            assert torch.allclose(torch.tensor(result['logits']), torch.tensor(source['logits']), atol=2e-5, rtol=2e-5)
                        if arm == 'full': assert first_transfer and final_transfer
                        if arm == 'late_full':
                            assert result['trace'][0] == source['trace'][0]
                            assert torch.allclose(torch.tensor(result['logits'][0]), torch.tensor(source['logits'][0]), atol=2e-5, rtol=2e-5)
                        if arm.startswith('random_'):
                            slot = int(arm.split('_')[1])
                            reference_norm = (donor[:, slot] - tensors['before'][:, slot]).norm()
                            assert torch.allclose(delta.norm(), reference_norm, atol=2e-5, rtol=2e-5)
                        donor_symbol = donor_result['trace'][target]['applied']
                        margin = result['logits'][target][donor_symbol] - result['logits'][target][1-donor_symbol]
                        row_id = f'{key}/{site}/{arm}'
                        bank['trials'][row_id] = tensors
                        row = {'id': row_id, 'case': key, 'donor': donor_key, 'seed': seed, 'site': site,
                               'arm': arm, 'target_invocation': target, 'rng_seed': rng_seed,
                               'first_transfer': first_transfer, 'final_transfer': final_transfer,
                               'donor_margin': margin, 'patch_norm': float(delta.norm()), 'result': result}
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                        stream.flush()
                        item = counts.setdefault(site + '/' + arm, {'n': 0, 'first_transfer': 0, 'final_transfer': 0})
                        item['n'] += 1
                        item['first_transfer'] += int(first_transfer)
                        item['final_transfer'] += int(final_transfer)
                        rows += 1
        with (out / f'activations_seed{seed}.pt').open('xb') as tensor_file:
            torch.save(bank, tensor_file)
        receipt = {'seed': seed, 'metadata': metadata, 'baseline_questions': len(cases), 'interventions': rows,
                   'counts': counts, 'max_fastpath_logit_difference': max_fastpath_difference,
                   'validity_gates': 'PASS', 'elapsed_worker_seconds': time.monotonic() - started}
        save(out / f'receipt_seed{seed}.json', receipt)
        summary['seeds'].append(receipt)
        print(f'Seed {seed}: {rows} interventions; validity gates PASS.', flush=True)
        if time.monotonic() >= deadline: raise TimeoutError('Worker deadline')
    summary['status'] = 'PASS_INSTRUMENTATION_NOT_A_CIRCUIT_CLAIM'
    summary['worker_wall_seconds'] = time.monotonic() - started
    assert summary['worker_wall_seconds'] < reg['budgets']['worker_wall_seconds']
    save(out / 'summary.json', summary)


def launch():
    out = HERE / 'results'
    save(out / 'launch.json', {'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                              'budget_seconds': read(HERE / 'registration.json')['budgets']['worker_wall_seconds'],
                              'retry': False})
    started = time.monotonic()
    with (out / 'stdout.log').open('x') as stdout, (out / 'stderr.log').open('x') as stderr:
        try:
            result = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'worker'],
                                    cwd=ROOT, stdout=stdout, stderr=stderr, timeout=120)
            receipt = {'exit_code': result.returncode, 'timed_out': False}
        except subprocess.TimeoutExpired:
            receipt = {'exit_code': None, 'timed_out': True}
    receipt['parent_wall_seconds'] = time.monotonic() - started
    save(out / 'process.json', receipt)
    print(json.dumps(receipt))
    if receipt['exit_code'] != 0: raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'run', 'worker'])
    command = parser.parse_args().command
    {'freeze': freeze, 'run': launch, 'worker': worker}[command]()
