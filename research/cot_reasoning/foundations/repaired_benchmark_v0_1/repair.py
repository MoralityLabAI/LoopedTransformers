"""Environment-side repair classification and paired scoring, never policy inputs."""
import importlib.util
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('strict_feasibility_certificate_module', HERE.parent / 'strict_feasibility_v0_1/audit.py')
certificate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(certificate)


def classify(task, public_question, game):
    """No source index, prediction or reward argument; unknown defects stay eligible."""
    metadata = game['metadata']
    if task == 'futoshiki':
        size, constraints = metadata['grid_size'], metadata['constraints']
        assert all(0 <= r < size and 0 <= c < size for r, c in metadata['prefilled_coords'])
        assert all(0 <= r < size and 0 <= c < size for a, b, _ in constraints for r, c in (a, b))
        visible = re.findall(r'\((\d+),(\d+)\)\s*([<>])\s*\((\d+),(\d+)\)', public_question)
        visible_constraints = [[[int(a)-1, int(b)-1], [int(c)-1, int(d)-1], s] for a, b, s, c, d in visible]
        if set(certificate.edges_from(visible_constraints)) != set(certificate.edges_from(constraints)):
            return None  # Not covered by this rule; do not silently repair a new defect.
        givens = certificate.enforced_givens(game['question'], metadata['prefilled_coords'])
        witness = certificate.find_witness(size, constraints, givens)
        if witness is not None:
            assert certificate.check_witness(size, constraints, givens, witness)
            return {'rule': 'futoshiki_strict_inequality_contradiction', 'grid_size': size,
                    'constraints': constraints, 'enforced_givens': [{'coord': list(k), 'value': v} for k, v in sorted(givens.items())],
                    'witness': witness, 'defect': 'verifier_unsatisfiable'}
    elif task == 'dyck_language_errors':
        if metadata.get('is_valid') is False and 'first_error_pos' in metadata and metadata['first_error_pos'] is None:
            return {'rule': 'dyck_invalid_null_error_position', 'is_valid': False, 'first_error_pos': None,
                    'defect': 'verifier_unsatisfiable'}
    elif task == 'word_sorting_mistake':
        thoughts = metadata.get('thoughts')
        label = game.get('answer')
        if not isinstance(thoughts, str) or not thoughts or thoughts not in public_question:
            return None
        ids = [int(x) for x in re.findall(r'(?:Thought|思考)\s+(\d+)\s*[:：]', thoughts)]
        if ids and ids == list(range(1, max(ids) + 1)) and str(label).isdigit() and int(label) > max(ids):
            return {'rule': 'sorting_label_after_visible_thoughts', 'visible_thought_ids': ids,
                    'official_label': int(label), 'thoughts_literal_in_question': True,
                    'defect': 'label_prompt_contradiction_not_verifier_impossibility'}
    return None


def dual_score(manifest, outcomes):
    """Pair exactly the same outcomes. Missing rows never receive fabricated scores."""
    ids = [r['source_index'] for r in manifest]
    if len(ids) != len(set(ids)): raise ValueError('Duplicate manifest rows')
    if set(outcomes) - set(ids): raise ValueError('Unknown outcome row')
    if any(type(value) not in (int, float) or value not in (0, 1) for value in outcomes.values()):
        raise ValueError('Official Boolean reward must be numeric 0 or 1')
    for row in manifest:
        if row['status'] not in ('eligible', 'quarantined'): raise ValueError('Unknown repair status')
        if row['status'] == 'quarantined' and not row.get('proof_id'): raise ValueError('Uncertified quarantine')

    def measure(rows):
        available = [r for r in rows if r['source_index'] in outcomes]
        complete = bool(rows) and len(rows) == len(available)
        correct = sum(outcomes[r['source_index']] for r in available)
        return {'rows': len(rows), 'scored_rows': len(available), 'correct_recorded': correct,
                'complete': complete, 'reward': correct / len(rows) if complete else None}

    tasks = {}
    for task in sorted({r['task_name'] for r in manifest}):
        raw = [r for r in manifest if r['task_name'] == task]
        retained = [r for r in raw if r['status'] == 'eligible']
        tasks[task] = {'raw': measure(raw), 'repaired': measure(retained), 'quarantined': len(raw)-len(retained)}
    return {'raw': measure(manifest), 'repaired': measure([r for r in manifest if r['status'] == 'eligible']),
            'by_task': tasks, 'task_coverage': len(tasks),
            'mastery_claim': False,
            'claim_boundary': 'Scoring alone cannot certify independent validation, policy provenance, or all-29-task mastery.'}
