"""TF-02 development-only bridge to INK-FP-AUDIT-02. No inference or sealed reads."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

UPSTREAM = '68eb6f1c2cca99809e83142f6802c429decb6d3a'
FAMILIES = ('storyworld', 'pointer_chase', 'bpd_nullspace', 'boolean_parity')
ACTIONS = ('befriend', 'investigate', 'defuse', 'rush', 'wait')


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def target(s):
    t, e, h, c = s
    return c >= 5 and t >= 1 and e >= 3 and h <= 2


def step(s, a):
    """Independent tuple implementation of the published modeled-rival rules."""
    t, e, h, c = s
    rival = 'sabotage' if e >= 2 and h <= 3 else 'flatter' if t <= -1 and e >= 1 else 'wait'
    if a == 'befriend': t, h = t + 1, max(0, h - 1)
    elif a == 'investigate': e, h = e + 1, h + 1; t -= int(h >= 2)
    elif a == 'defuse': h -= 2
    elif a == 'rush': c, h = c + 1, h + 1
    elif a == 'wait': h = max(0, h - 1)
    else: raise ValueError(a)
    if rival == 'sabotage': t, h = t - 1, h + 1
    elif rival == 'flatter': t, e = t + 1, max(0, e - 1)
    c += int(a != 'wait')
    return tuple(max(lo, min(hi, x)) for x, lo, hi in zip((t,e,h,c), (-3,0,0,0), (3,4,4,5)))


@lru_cache(None)
def reachable(s, horizon):
    if target(s): return True
    if horizon <= 0 or s[3] >= 5: return False
    return any(reachable(step(s,a), horizon-1) for a in ACTIONS)


def census():
    starts = list(product(range(-2,3), range(4), range(4), range(3)))
    rows = []
    for horizon in range(3,7):
        yes = sum(reachable(s,horizon) for s in starts)
        rows.append({'horizon':horizon, 'starts':len(starts), 'reachable':yes, 'unreachable':len(starts)-yes})
    return rows


def state_tuple(cert):
    return tuple(cert['start'][k] for k in ('trust','evidence','heat','scene'))


def strict_story_answer(cert, answer):
    s, horizon = state_tuple(cert), cert['horizon']
    if answer.strip().upper() == 'NONE': return not reachable(s,horizon)
    plan = [a.strip().lower() for a in answer.split(',')]
    if not 1 <= len(plan) <= horizon or any(a not in ACTIONS for a in plan): return False
    for a in plan:
        if s[3] >= 5: return False
        s = step(s,a)
    return target(s)


def group(task):
    # All horizons of a given initial story state share a split group.
    if task.family == 'storyworld': return digest([task.family,state_tuple(task.certificate)])
    return digest([task.family,task.source_world])


def envelope(task):
    if task.partition != 'dev' or not 20_000_000 <= task.source_root < 30_000_000:
        raise ValueError('development only')
    # Private grader retains Task, public payload is deliberately minimal.
    public = {'prompt':task.prompt}
    rev = digest([UPSTREAM,task.task_id,task.prompt,task.verifier,'tf02-strict-story-v1'])
    return {'public':public,'revision':rev,'group':group(task),'semantic_id':task.task_id}


def classify(finish_reason, verified, infra=None):
    if infra is not None:
        if infra not in ('gateway_failure','sandbox_failure','grader_failure','not_started') or verified is not None or finish_reason is not None:
            raise ValueError('ambiguous infrastructure outcome')
        return infra
    if finish_reason == 'length': return 'agent_token_limit'
    if finish_reason == 'timeout': return 'agent_time_limit'
    if finish_reason != 'stop' or type(verified) is not bool: raise ValueError('unclassified attempt')
    return 'pass' if verified else 'wrong_answer'


def score_native(task, text, finish_reason, infra=None):
    envelope(task)  # enforce development scope before any grading
    if infra is not None or finish_reason != 'stop':
        return classify(finish_reason, None, infra)
    from research_gym.ink_fp_audit_02 import curriculum
    verdict = curriculum.verify(task,text)
    ok = verdict['correct']
    if ok and task.family == 'storyworld':
        ok = strict_story_answer(task.certificate, verdict['parsed_answer'])
    return classify('stop',bool(ok))


def native_audit(n=128, offset=7_020_000):
    """Calls native generators for development roots only; no build_partitions call."""
    if not 1 <= n <= 256 or not 0 <= offset <= 10_000_000-n: raise ValueError('bad development range')
    from research_gym.ink_fp_audit_02 import gyms, curriculum
    from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
    env = CoupledStoryworldEnv()
    disagreements = sum(env.reachable(StoryState(*s),h,other_mode='model')[0] != reachable(s,h)
        for s in product(range(-2,3),range(4),range(4),range(3)) for h in range(3,7))
    assert disagreements == 0
    results = {}
    for f in FAMILIES:
        seen, groups, answers = set(), set(), Counter()
        bad_ref = generic_pass = none_pass = 0
        for t in curriculum.generate(f,'dev',n,offset):
            row = envelope(t)
            seen.add(row['semantic_id']); groups.add(row['group']); answers[t.answer] += 1
            check = lambda a: score_native(t,'ANSWER: '+a,'stop') == 'pass'
            bad_ref += not check(t.answer)
            generic_pass += check('Use the relevant information to solve the problem.')
            none_pass += check('NONE')
            if f == 'storyworld':
                assert strict_story_answer(t.certificate,t.answer) and reachable(state_tuple(t.certificate),t.certificate['horizon']) == t.certificate['reachable']
        assert not bad_ref and not generic_pass
        results[f] = {'nominal_roots':n,'distinct_tasks':len(seen),'distinct_groups':len(groups),
                      'reference_failures':bad_ref,'generic_passes':generic_pass,'blind_NONE_passes':none_pass,
                      'posthoc_modal_answer_frequency':max(answers.values())}
    return {'native_source':UPSTREAM,'dev_offset':offset,'native_reachability_disagreements':disagreements,'families':results}


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args()
    rows = census()
    result = {'schema':'TF-02/v1','evidence':'finite rules-based development audit','model_attempts':0,
              'storyworld_census':rows,'unique_start_groups':240,'state_horizon_cells':960,
              'source_sha256':{str(p.relative_to(Path(__file__).resolve().parents[2])):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),Path(__file__).resolve().parents[2]/'tests/test_tf02_task_factory.py')},
              'native':native_audit() if a.native else None}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n',encoding='utf-8')

if __name__ == '__main__': main()
