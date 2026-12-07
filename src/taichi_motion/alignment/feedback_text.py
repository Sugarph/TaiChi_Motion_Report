"""Literal, qualified descriptions of saved observations; no scientific recalculation."""
from collections import Counter, defaultdict
from copy import deepcopy
import math

POLICY = 'source-aware-20261106-confirmed-2s'
VERSION = '1.1.0'
COMPONENTS = {
    'left_elbow': ('left-elbow', 'projected left-elbow angle', 2),
    'right_elbow': ('right-elbow', 'projected right-elbow angle', 2),
    'right_wrist_x': ('right-wrist position', 'normalized right-wrist x coordinate', 3),
    'right_wrist_y': ('right-wrist position', 'normalized right-wrist y coordinate', 3),
}
SOURCE = {'clear','cut','unknown','boundary'}
ORIGINAL = {'alignment_sensitive','no_persistent_direction','boundary_excluded','stable_under_tested_maps','invalid_correspondence'}
EPISODE_STATUS = {'not_candidate','emitted','short_candidate'}
MATCHING = 'Exact matching remains unverified.'
EMPTY = 'No reportable difference was found for this component under the current settings. This does not establish that the movement is the same or correct.'
EXPLANATION_CONTEXT = 'These notices concern parts of the full evaluated S3 Segment for this component, not necessarily the reported episode.'
RANGE_NOTE = 'This range describes constituent signed window means, not a confidence interval, peak error or a separate episode average.'

def identity(row):
    return str(row['case_id']), str(row['segment']), str(row['component'])

def record_id(row):
    return '|'.join(identity(row))

def number(value):
    if isinstance(value, bool):
        raise ValueError('Boolean measurement')
    try:
        x = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError('Invalid numeric value') from exc
    if not math.isfinite(x):
        raise ValueError('Nonfinite measurement')
    return x

def display(value, digits, signed=False):
    x=number(value)
    text=format(x, ('+' if signed else '') + f'.{digits}f')
    if x != 0 and float(text)==0:
        raise ValueError('Display hides a nonzero value')
    if float(text)==0:
        text=format(0., ('+' if signed else '') + f'.{digits}f')
    return text.replace('-', '−')

def format_episode(report: dict, episode_index: int) -> dict:
    component=report['component']
    if component not in COMPONENTS:
        raise ValueError('Unknown component')
    e=report['episodes'][episode_index]
    if identity(e)!=identity(report):
        raise ValueError('Episode identity mismatch')
    if e['scenario']!='confirmed' or number(e['window'])!=2:
        raise ValueError('Unexpected episode policy')
    if e['source_status']!='no_audited_cut_in_local_support' or e['matching_status']!='unchanged_tested_map_agreement_not_ground_truth':
        raise ValueError('Unexpected episode qualification')
    start,end,lo,hi=map(number,(e['start'],e['end'],e['signed_mean_min'],e['signed_mean_max']))
    if start<0 or end<=start or end-start<.6-1e-7 or lo>hi:
        raise ValueError('Invalid interval or range')
    sign=e['direction']
    if not ((sign=='positive' and lo>0) or (sign=='negative' and hi<0)):
        raise ValueError('Direction disagrees with signed range')
    if round(start,1)>=round(end,1):
        raise ValueError('Display collapses interval')
    title,label,digits=COMPONENTS[component]
    interval=f'{display(start,1)}–{display(end,1)} s ({display(end-start,1)} s)'
    a,b=display(lo,digits,True),display(hi,digits,True)
    magnitude=f'{a}° to {b}°' if digits==2 else f'{a} to {b} body units'
    limits=[MATCHING, 'No audited source cut crosses this episode\'s checked local support; this does not establish correct matching or technique.', RANGE_NOTE]
    if digits==3:
        axis='horizontal' if component.endswith('x') else 'vertical'
        limits.append(f'This is a normalized image-coordinate measurement ({axis} axis), not an anatomical direction or percentage error.')
    return dict(episode_index=episode_index,title=f'Possible {title} difference',
                observation=f'The query\'s {label} was {"larger" if sign=="positive" else "smaller"} during reference time {interval}.',
                reference_interval_text=interval,
                detail=f'Signed window means: {magnitude} across the tested maps and windows.',limitations=limits)

def validate_packet(packet: dict, centers: list[dict]) -> None:
    if packet.get('schema')!='taichi-source-qualified-report-v1' or packet.get('policy_id')!=POLICY or packet.get('scenario')!='confirmed' or number(packet.get('window_seconds'))!=2:
        raise ValueError('Unsupported packet policy/schema')
    if not isinstance(packet.get('method_frozen'),bool):
        raise ValueError('Missing freeze state')
    reports=packet.get('reports',[])
    if not reports:
        raise ValueError('Empty packet')
    indexed={identity(r):r for r in reports}
    if len(indexed)!=len(reports):
        raise ValueError('Duplicate report identity')
    grouped=defaultdict(list); seen=set()
    for c in centers:
        if c['scenario']!='confirmed' or number(c['window'])!=2:
            raise ValueError('Unfiltered center policy')
        key=identity(c); ck=(*key,number(c['time']))
        if key not in indexed or ck in seen:
            raise ValueError('Unknown or duplicate center')
        seen.add(ck)
        if c['source_status'] not in SOURCE or c['original_status'] not in ORIGINAL or c['original_episode_status'] not in EPISODE_STATUS:
            raise ValueError('Unknown center status')
        if number(c['bin_end'])<=number(c['bin_start']):
            raise ValueError('Invalid center bin')
        grouped[key].append(c)
    for key,r in indexed.items():
        if r['component'] not in COMPONENTS or not str(r['segment']).isdigit():
            raise ValueError('Invalid component/segment')
        if r.get('assessment_score','missing') is not None or r['matching_status']!='not_verified_by_source_validity':
            raise ValueError('Unsupported report qualification')
        if not grouped[key] or dict(Counter(c['source_status'] for c in grouped[key]))!=r['center_status_counts']:
            raise ValueError('Missing/inconsistent center evidence')
        values=[number(r[k]) for k in ('original_seconds','source_cut_removed_seconds','source_unknown_removed_seconds','fragmentation_loss_seconds','retained_seconds')]
        if any(v<0 for v in values) or abs(values[0]-sum(values[1:]))>1e-7:
            raise ValueError('Invalid duration accounting')
        if abs(sum(number(e['end'])-number(e['start']) for e in r['episodes'])-values[-1])>1e-7:
            raise ValueError('Episode duration mismatch')
        expected='retained_reference_relative_difference' if r['episodes'] else 'no_reportable_feedback_not_a_good_score'
        if r['output_status']!=expected:
            raise ValueError('Output status mismatch')
        previous=-1.
        for i,e in enumerate(r['episodes']):
            format_episode(r,i)
            if number(e['start'])<previous-1e-7:
                raise ValueError('Overlapping or unordered episodes')
            previous=number(e['end'])
    for value in packet.get('review_cases',{}).values():
        r=value['report']
        if indexed.get(identity(r))!=r:
            raise ValueError('Review lookup differs from report')

def summarize_explanations(report: dict, centers: list[dict]) -> list[dict]:
    out=[]
    def add(code,text):out.append(dict(code=code,scope='parts_of_this_component_parent',text=text))
    for field,code,reason in [('source_cut_removed_seconds','cut_removed','required support crosses confirmed recording jumps'),('source_unknown_removed_seconds','unknown_removed','required source or mapping support is insufficient'),('fragmentation_loss_seconds','fragment_removed','remaining fragments are shorter than the episode minimum')]:
        value=number(report[field])
        if value>0:add(code,f'{display(value,1)} component-seconds of originally emitted output were removed because {reason}.')
    counts=report['center_status_counts']
    if counts.get('cut',0):add('cut_support','Some checked support crosses confirmed recording jumps. '+('This does not invalidate retained episodes elsewhere in this parent.' if report['episodes'] else 'This describes a source limitation, not a confirmed movement fault.'))
    if counts.get('unknown',0):add('unknown_support','Some checked source or mapping support is insufficient; affected observations are unavailable.')
    if counts.get('boundary',0):add('boundary','Reporting excludes time points whose full analysis window would extend outside the evaluated S3 Segment.')
    clear=[c for c in centers if c['source_status']=='clear']
    labels={'alignment_sensitive':'Some source-clear centers do not give a consistent description across the tested maps.', 'no_persistent_direction':'Some source-clear centers do not sustain a difference beyond the reporting threshold in one direction.', 'invalid_correspondence':'Some source-clear centers have invalid correspondence; no movement conclusion is available there.'}
    for status,text in labels.items():
        if any(c['original_status']==status for c in clear):add(status,text)
    if any(c['original_episode_status']=='short_candidate' for c in clear):add('short_candidate','Some candidate runs are shorter than the minimum reportable episode.')
    return out

def format_summary(report: dict) -> str:
    if report['episodes']:
        return 'Retained reference-relative observations; their cause and technique correctness remain unresolved.'
    if number(report['original_seconds']) > 0:
        return (f"Before source-validity checks, observations totaling {display(report['original_seconds'],1)} component-seconds met the reporting criteria. "
                'All of that output was subsequently excluded; the reasons are listed below. '
                'No reportable observations remain for this component. '
                'This does not establish that the movement is the same or correct.')
    return EMPTY


def build_feedback(packet: dict, centers: list[dict], *, input_hashes: dict[str,str]) -> dict:
    validate_packet(packet,centers)
    grouped=defaultdict(list)
    for c in centers:grouped[identity(c)].append(c)
    records=[]
    for r in packet['reports']:
        records.append(dict(record_id=record_id(r),source_record=deepcopy(r),
            episode_messages=[format_episode(r,i) for i in range(len(r['episodes']))],
            summary=format_summary(r),
            explanation_context=EXPLANATION_CONTEXT,
            explanations=summarize_explanations(r,grouped[identity(r)]),
            evidence_status=dict(matching=MATCHING,source='Source qualification applies to each retained episode; other parts may be excluded.')))
    return dict(schema='taichi-feedback-text-v1',template_version=VERSION,policy_id=POLICY,
        input_hashes=deepcopy(input_hashes),method_frozen=packet['method_frozen'],feedback_status='experimental',
        reports=records,review_cases={k:record_id(v['report']) for k,v in packet.get('review_cases',{}).items()})
