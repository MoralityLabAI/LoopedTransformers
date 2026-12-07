from types import SimpleNamespace
import pytest
from research.tf02_task_factory.bridge import census, reachable, step, strict_story_answer, envelope, classify, native_audit


def test_census():
    rows = census()
    assert len(rows) == 4 and sum(r['starts'] for r in rows) == 960
    assert all(r['reachable']+r['unreachable']==240 for r in rows)
    assert [r['reachable'] for r in rows] == sorted(r['reachable'] for r in rows)


def test_rules():
    assert step((1,2,3,3),'investigate') == (-1,3,4,4)
    assert step((-2,1,0,1),'befriend') == (0,0,0,2)
    assert not reachable((0,0,0,0),0)
    assert reachable((1,3,0,5),0)


def test_terminal_suffix():
    cert={'start':dict(trust=2,evidence=3,heat=0,scene=4),'horizon':3}
    assert strict_story_answer(cert,'befriend')
    assert not strict_story_answer(cert,'befriend,wait')
    assert not strict_story_answer(cert,'befriend,')
    assert not strict_story_answer(cert,'NONE')


def test_envelope():
    t=SimpleNamespace(partition='dev',source_root=27020000,source_world='storyworld:27020000',family='storyworld',task_id='abc',prompt='question',answer='secret',verifier='v1',certificate={'start':dict(trust=0,evidence=0,heat=0,scene=0),'horizon':3})
    r=envelope(t)
    assert r['public']=={'prompt':'question'}
    t.certificate['horizon']=4; t.task_id='def'; t.prompt='other'
    assert envelope(t)['group']==r['group'] and envelope(t)['revision']!=r['revision']
    t.partition='sealed'
    with pytest.raises(ValueError): envelope(t)


def test_classify():
    assert classify('length',False)=='agent_token_limit'
    assert classify('stop',False)=='wrong_answer'
    assert classify('stop',True)=='pass'
    assert classify(None,None,'gateway_failure')=='gateway_failure'
    with pytest.raises(ValueError): classify('stop',True,'gateway_failure')
    with pytest.raises(ValueError): classify('unknown',False)


def test_native():
    pytest.importorskip('research_gym.ink_fp_audit_02.curriculum')
    result=native_audit(n=8)
    assert result['native_reachability_disagreements']==0
    assert len(result['families'])==4
