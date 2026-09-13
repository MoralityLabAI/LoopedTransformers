"""Audit saved interventions and replay literal symbols; no neural forward calls."""
import json
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import HERE, ROOT, PREVIOUS, read, sha, save
from research.cot_reasoning.eval_to_skill.v0_1.skill_engine import Card, compile_skill


def main():
    out = HERE / 'results'
    reg, summary = read(HERE / 'registration.json'), read(out / 'summary.json')
    assert summary['status'] == 'PASS_INSTRUMENTATION_NOT_A_CIRCUIT_CLAIM'
    assert summary['worker_wall_seconds'] < reg['budgets']['worker_wall_seconds']
    assert read(out / 'process.json')['exit_code'] == 0
    for relative, digest in read(out / 'source_freeze.json').items():
        assert sha(ROOT / relative) == digest, relative
    questions = {f"{c['template']}:{c['bit']}": c['question'] for c in read(out / 'questions.json')}
    skills = {c['name']: compile_skill(Card.from_dict(c)) for c in read(PREVIOUS / 'cards.json')}
    aggregated, checked = {}, 0
    torch.set_num_threads(1)
    for seed in reg['seeds']:
        baselines = read(out / f'baseline_seed{seed}.json')
        tensors = torch.load(out / f'activations_seed{seed}.pt', map_location='cpu', weights_only=True)
        rows = [json.loads(line) for line in (out / f'trials_seed{seed}.jsonl').read_text().splitlines()]
        expected_ids = {f'{case}/{site}/{arm}' for case in questions for site in reg['sites'] for arm in reg['arms_per_site']}
        assert len(rows) == len(expected_ids) and {r['id'] for r in rows} == expected_ids
        assert set(tensors['trials']) == expected_ids
        for row in rows:
            arm, site, target = row['arm'], row['site'], row['target_invocation']
            result, source, donor = row['result'], baselines[row['case']], baselines[row['donor']]
            pair = tensors['trials'][row['id']]
            before, after = pair['before'], pair['after']
            original = tensors['baseline'][row['case']][target][site]
            replacement = tensors['baseline'][row['donor']][target][site]
            assert torch.equal(before, original)
            delta = after - before
            assert abs(float(delta.norm()) - row['patch_norm']) < 2e-5
            if arm == 'sham':
                assert torch.equal(after, before) and result['trace'] == source['trace']
                assert result['answer'] == source['answer']
                assert torch.allclose(torch.tensor(result['logits']), torch.tensor(source['logits']), atol=2e-5, rtol=2e-5)
            elif arm in ('full', 'late_full'):
                assert torch.equal(after, replacement)
            else:
                slot = int(arm.split('_')[1])
                for other in range(6):
                    if other != slot: assert torch.equal(after[:, other], before[:, other])
                if arm.startswith('slot_'): assert torch.equal(after[:, slot], replacement[:, slot])
                else:
                    assert torch.allclose(delta.norm(), (replacement[:, slot] - before[:, slot]).norm(), atol=2e-5, rtol=2e-5)
            if arm == 'late_full':
                assert target == 1 and result['trace'][0] == source['trace'][0]
                assert torch.allclose(torch.tensor(result['logits'][0]), torch.tensor(source['logits'][0]), atol=2e-5, rtol=2e-5)
            # Recompute actual readout from saved raw encoder activations and head weights.
            computed_logits = (pair['encoder_output'].flatten(1) @ tensors['head_weight'].T + tensors['head_bias'])[0, :2]
            assert torch.allclose(computed_logits, torch.tensor(result['logits'][target]), atol=2e-5, rtol=2e-5)
            position = [0]
            def replay(op, left, right):
                index = position[0]
                step = result['trace'][index]
                assert (op, left, right) == (step['op'], step['left'], step['right'])
                assert step['proposed'] == step['applied'] == int(torch.tensor(result['logits'][index]).argmax())
                position[0] += 1
                return step['applied']
            skill = skills['anchored_parity_tree' if row['case'].startswith('parity_') else 'boolean_expression']
            replayed = skill.run(questions[row['case']], replay)
            assert replayed['answer'] == result['answer'] and position[0] == len(result['trace'])
            first = result['trace'][0]['applied'] == donor['trace'][0]['applied']
            final = result['answer'] == donor['answer']
            assert first == row['first_transfer'] and final == row['final_transfer']
            if arm == 'full': assert first and final
            donor_bit = donor['trace'][target]['applied']
            assert abs(row['donor_margin'] - (result['logits'][target][donor_bit] - result['logits'][target][1-donor_bit])) < 1e-6
            item = aggregated.setdefault(site + '/' + arm, {'n': 0, 'first_transfer': 0, 'final_transfer': 0})
            item['n'] += 1
            item['first_transfer'] += int(first)
            item['final_transfer'] += int(final)
            checked += 1
    artifact_hashes = {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != 'audit.json'}
    save(out / 'audit.json', {'status': 'PASS', 'interventions_checked': checked, 'neural_forward_calls': 0,
                             'checks': 'Frozen sources, completeness, raw activation edits, matched norms, readout recomputation, literal trace replay, control gates, metrics.',
                             'limits': 'Reuses the existing symbolic parser/executor. Does not independently rerun transformer internals or establish a unique circuit.',
                             'aggregated': aggregated, 'artifact_sha256': artifact_hashes})
    print(json.dumps({'status': 'PASS', 'interventions_checked': checked, 'aggregated': aggregated}, indent=2))


if __name__ == '__main__': main()
