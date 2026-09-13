"""Post-build proof audit and explicitly historical paired score demonstration."""
from pathlib import Path
from build import HERE, ROOT, read, save, sha, split_hash
from repair import certificate, dual_score


def main():
    out = HERE / 'results'
    for path, expected in read(out / 'source_freeze.json').items(): assert sha(path) == expected, path
    manifest, proofs, summary = read(out / 'manifest.json'), read(out / 'proofs.json'), read(out / 'summary.json')
    assert len(manifest) == 11647 and len({r['source_index'] for r in manifest}) == 11647
    assert {r['source_index'] for r in manifest} == set(range(11647))
    assert len({r['task_name'] for r in manifest}) == 29
    partitions = {s: [r for r in manifest if r['split'] == s] for s in ('training', 'evaluation')}
    for split, rows in partitions.items(): assert split_hash(rows) == summary['split_sha256'][split]
    assert not ({r['question_hash'] for r in partitions['training']} & {r['question_hash'] for r in partitions['evaluation']})
    checked = 0
    for row in manifest:
        identity = f"{row['task_name']}:{row['question_hash']}"
        assert (row['status'] == 'quarantined') == bool(row['proof_id'])
        if row['status'] == 'eligible':
            assert identity not in proofs
            continue
        assert row['proof_id'] == identity and identity in proofs
        proof = proofs[identity]
        if proof['rule'] == 'futoshiki_strict_inequality_contradiction':
            assert row['task_name'] == 'futoshiki'
            givens = {tuple(g['coord']): g['value'] for g in proof['enforced_givens']}
            assert certificate.check_witness(proof['grid_size'], proof['constraints'], givens, proof['witness'])
        elif proof['rule'] == 'dyck_invalid_null_error_position':
            assert row['task_name'] == 'dyck_language_errors'
            assert proof['is_valid'] is False and proof['first_error_pos'] is None
            try: int(str(proof['first_error_pos']))
            except ValueError: pass
            else: raise AssertionError('Null-error verifier certificate invalid')
        elif proof['rule'] == 'sorting_label_after_visible_thoughts':
            assert row['task_name'] == 'word_sorting_mistake'
            ids = proof['visible_thought_ids']
            assert ids == list(range(1, len(ids)+1)) and proof['official_label'] > max(ids)
            assert proof['thoughts_literal_in_question']
        else: raise AssertionError('Unregistered exclusion')
        checked += 1
    assert set(proofs) == {r['proof_id'] for r in manifest if r['proof_id']}
    for split, rows in partitions.items():
        for task in {r['task_name'] for r in rows}:
            selected = [r for r in rows if r['task_name'] == task]
            observed = {'raw': len(selected), 'retained': sum(r['status'] == 'eligible' for r in selected),
                        'quarantined': sum(r['status'] == 'quarantined' for r in selected)}
            assert observed == summary['counts'][split+'/'+task] and observed['retained'] > 0
    audit_record = {'status': 'PASS', 'rows_checked': len(manifest), 'quarantines_checked': checked,
                    'all_29_tasks_retained_in_both_splits': True, 'original_split_hashes_preserved': True,
                    'audit_source_sha256': sha(__file__), 'model_forward_calls': 0,
                    'artifact_sha256': {p.name: sha(p) for p in out.iterdir() if p.is_file()},
                    'limits': 'Validates frozen builder provenance and saved proof arithmetic. Does not certify validity of all retained rows or independently rerun official models/verifiers.'}
    save(out / 'audit_v0_2.json', audit_record)
    records = {
        'futoshiki': ('data/audits/intellect3_logic_futoshiki_source_contradictions.json', 'heldout_receipt'),
        'dyck_language_errors': ('data/audits/intellect3_logic_dyck_language_errors_source_contradiction.json', 'heldout_receipt'),
        'word_sorting_mistake': ('data/audits/intellect3_logic_word_sorting_mistake_source_contradictions.json', 'heldout_receipt')}
    outcomes, lineage, aggregate_only = {}, {}, {}
    for task, (audit_path, receipt_field) in records.items():
        original = read(ROOT / audit_path)[receipt_field]
        path = ROOT / original['path']
        assert sha(path) == original['sha256']
        receipt = read(path)
        task_stats = receipt.get('by_task', {}).get(task, receipt)
        selected = [r for r in partitions['evaluation'] if r['task_name'] == task]
        ids = {r['source_index'] for r in selected}
        failures = [f['source_index'] for f in receipt['failures'] if f.get('task_name', task) == task]
        assert len(failures) == len(set(failures)) and set(failures) <= ids
        assert len(ids) == task_stats['rows']
        if len(ids) - len(failures) != task_stats['correct']:
            # Never infer unlisted rows passed when the archived failure list was truncated.
            quarantined = [r for r in selected if r['status'] == 'quarantined']
            assert task == 'futoshiki' and all(proofs[r['proof_id']]['defect'] == 'verifier_unsatisfiable' for r in quarantined)
            assert len(failures) < len(ids) - task_stats['correct']
            retained = len(ids) - len(quarantined)
            aggregate_only[task] = {'raw_correct': task_stats['correct'], 'raw_rows': len(ids),
                                   'raw_reward': task_stats['correct']/len(ids),
                                   'repaired_correct': task_stats['correct'], 'repaired_rows': retained,
                                   'repaired_reward': task_stats['correct']/retained,
                                   'recorded_failure_rows': len(failures),
                                   'implied_total_failures': len(ids)-task_stats['correct'],
                                   'row_outcomes_reconstructed': False,
                                   'inference': 'Raw accepted count unchanged because every quarantined row is independently certified unacceptably constrained under the same pinned verifier. No identities assigned to unlisted historical outcomes.'}
            lineage[task] = {'receipt': original['path'], 'sha256': original['sha256'],
                             'method': 'Aggregate-only arithmetic from immutable raw total and independently verified impossibility certificates.'}
            continue
        for index in ids: outcomes[index] = int(index not in failures)
        lineage[task] = {'receipt': original['path'], 'sha256': original['sha256'],
                         'method': 'Reconstruct binary outcomes from exhaustive failure list and corroborated task totals, not prediction-text replay.'}
    paired = dual_score(partitions['evaluation'], outcomes)
    assert paired['raw']['reward'] is None and paired['repaired']['reward'] is None
    for task in set(records) - set(aggregate_only):
        assert paired['by_task'][task]['raw']['complete'] and paired['by_task'][task]['repaired']['complete']
    save(out / 'historical_dual_scores.json', {'evidence_type': 'post_hoc_historical_receipt_accounting',
                                            'model_forward_calls': 0, 'fresh_evaluation': False,
                                            'independent_validation': False, 'tasks_with_row_outcomes': sorted(set(records)-set(aggregate_only)),
                                            'lineage': lineage, 'scores': paired, 'aggregate_only': aggregate_only,
                                            'claim_boundary': 'Same historical outcomes, two denominators. No model improvement and no all-29-task score.'})
    print({'audit': 'PASS', 'quarantines': checked,
           'historical_scores': {task: paired['by_task'][task] for task in set(records)-set(aggregate_only)},
           'aggregate_only': aggregate_only})


if __name__ == '__main__': main()
