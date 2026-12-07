import copy
import csv
import json
from pathlib import Path
import pytest
from taichi_motion.alignment.feedback_text import build_feedback, format_episode, validate_packet

ROOT = Path(__file__).resolve().parents[1]

@pytest.fixture
def inputs():
    packet = json.loads((ROOT/'reports/source_validity/20261106_integration/qualified_report.json').read_text())
    with (ROOT/'reports/source_validity/20261106/center_validity.csv').open() as f:
        centers = [r for r in csv.DictReader(f) if r['scenario']=='confirmed' and float(r['window'])==2]
    return packet, centers

def test_real_packet_and_known_examples(inputs):
    p,c=inputs; original=copy.deepcopy(p)
    result=build_feedback(p,c,input_hashes={'test':'fixture'})
    assert p==original
    assert len(result['reports'])==380
    assert sum(len(r['episode_messages']) for r in result['reports'])==115
    assert all(a['source_record']==b for a,b in zip(result['reports'],p['reports']))
    by_id={r['record_id']:r for r in result['reports']}
    r=by_id[result['review_cases']['R06']]
    m=r['episode_messages'][0]
    assert m['reference_interval_text']=='105.3–106.7 s (1.4 s)'
    assert 'right-elbow angle was smaller' in m['observation']
    assert '−16.98° to −12.82°' in m['detail']
    assert 'Exact matching remains unverified.' in m['limitations']
    r=by_id[result['review_cases']['R05']]
    assert '+0.140 to +0.272 body units' in r['episode_messages'][0]['detail']
    r=by_id[result['review_cases']['R07']]
    assert not r['episode_messages'] and 'does not establish' in r['summary']
    assert any(e['code']=='cut_removed' and '0.6' in e['text'] for e in r['explanations'])

@pytest.mark.parametrize('component',['left_elbow','right_elbow','right_wrist_x','right_wrist_y'])
@pytest.mark.parametrize('sign',[-1,1])
def test_all_components_both_signs(inputs,component,sign):
    r=copy.deepcopy(inputs[0]['review_cases']['R06']['report']);r['component']=component
    e=r['episodes'][0];e['component']=component;e['direction']='positive' if sign>0 else 'negative'
    e['signed_mean_min'],e['signed_mean_max']=('6','9') if sign>0 else ('-9','-6')
    m=format_episode(r,0)
    assert ('larger' if sign>0 else 'smaller') in m['observation']
    assert ('°' if 'elbow' in component else 'body units') in m['detail']

@pytest.mark.parametrize('field,value',[('start','nan'),('end','100'),('signed_mean_min','3'),('signed_mean_max','-20'),('direction','unknown'),('start','106.69')])
def test_bad_episode_is_rejected(inputs,field,value):
    r=copy.deepcopy(inputs[0]['review_cases']['R06']['report']);r['episodes'][0][field]=value
    with pytest.raises(ValueError):format_episode(r,0)

def test_duplicate_missing_rows_and_wrong_policy(inputs):
    p,c=inputs
    q=copy.deepcopy(p);q['reports'].append(q['reports'][0])
    with pytest.raises(ValueError):validate_packet(q,c)
    with pytest.raises(ValueError):validate_packet(p,[])
    q=copy.deepcopy(p);q['policy_id']='other'
    with pytest.raises(ValueError):validate_packet(q,c)

def test_partial_exclusion_does_not_erase_retained_episode(inputs):
    p,c=inputs; out=build_feedback(p,c,input_hashes={})
    partial=[r for r in out['reports'] if r['episode_messages'] and r['source_record']['center_status_counts'].get('cut',0)]
    assert partial
    assert all(any(e['code']=='cut_support' for e in r['explanations']) for r in partial)
    assert all('Exact matching remains unverified.' in m['limitations'] for r in out['reports'] for m in r['episode_messages'])

def test_empty_cut_notice_does_not_imply_retained_episodes(inputs):
    out=build_feedback(*inputs,input_hashes={})
    r=next(r for r in out['reports'] if r['record_id']==out['review_cases']['R07'])
    assert not any('retained episodes elsewhere' in e['text'] for e in r['explanations'])

@pytest.mark.parametrize('status_field',['source_status','original_status','original_episode_status'])
def test_unknown_status_rejected(inputs,status_field):
    p,c=inputs;c=copy.deepcopy(c);c[0][status_field]='invented'
    with pytest.raises(ValueError):validate_packet(p,c)

def test_shared_wrong_clock_does_not_gain_confidence(inputs):
    # Supplied identical-map residual could come from a shared wrong clock.
    # The renderer has no ground-truth clock and must not claim it detects this.
    r=copy.deepcopy(inputs[0]['review_cases']['R06']['report'])
    m=format_episode(r,0)
    expected=json.loads((ROOT/'tests/fixtures/feedback_text_v1.json').read_text(encoding='utf-8'))
    assert expected['shared_wrong_clock']['expected_matching'] in m['limitations']
    assert m['title'].startswith('Possible ')

def test_hand_written_fixture_facts(inputs):
    facts=json.loads((ROOT/'tests/fixtures/feedback_text_v1.json').read_text(encoding='utf-8'))
    for case in ['R05','R06']:
        m=format_episode(inputs[0]['review_cases'][case]['report'],0)
        assert m['reference_interval_text']==facts[case]['interval']
        assert facts[case]['range'] in m['detail']
