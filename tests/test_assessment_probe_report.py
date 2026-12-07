import pytest
from scripts.report_assessment_probe import summarize


def test_summary_pools_counts_and_weights_endpoint_errors():
    rows=[]
    for count, matched, error, denominator in [(2,1,2,10),(8,8,0,20)]:
        rows.append(dict(case_id=str(count),true_count=count,matched=matched,predicted_count=matched,
            extra=0,true_seconds=count,intersection_seconds=matched,false_seconds=0,
            eligible_component_seconds=denominator,onset_mae=error,end_mae=error,
            common_eligible_seconds=denominator,common_false_seconds=0,common_recovered_seconds=matched,
            common_true_seconds=count,withheld_seconds=0,boundary_seconds=0,
            prediction_unknown_seconds=0,short_candidate_seconds=0))
    out=summarize(rows)
    assert out['event_recall']==pytest.approx(.9)
    assert out['onset_mae']==pytest.approx(2/9)
    assert out['eligible_component_seconds']==30


def test_empty_category_has_no_invented_perfect_recall():
    out=summarize([])
    assert out['event_recall'] is None
    assert out['false_duration_rate'] is None
