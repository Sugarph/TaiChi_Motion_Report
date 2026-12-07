import pytest
from scripts.sustained_assessment import sustained_events


def e(a,b,d="positive"):
    return dict(start=a,end=b,direction=d)


def test_brief_gap_groups_but_active_duration_excludes_gap():
    result=sustained_events([e(0,.4),e(.6,1)], [e(0,2)])
    assert len(result)==1
    assert result[0]["active_seconds"]==pytest.approx(.8)
    assert result[0]["gap_seconds"]==pytest.approx(.2)
    assert result[0]["native_events"]==2


def test_unknown_and_opposite_gaps_are_never_joined():
    assert sustained_events([e(0,.4),e(.5,.9)], [e(0,.4),e(.5,.9)])==[]
    assert sustained_events([e(0,.4),e(.4,.5,"negative"),e(.5,.9)], [e(0,1)])==[]


def test_short_burst_and_low_occupancy_do_not_qualify():
    assert sustained_events([e(0,.5)], [e(0,2)])==[]
    assert sustained_events([e(0,.3),e(.5,.8)], [e(0,2)])==[]


def test_exact_minimum_and_gap_limit():
    assert len(sustained_events([e(0,.6)], [e(0,2)]))==1
    assert sustained_events([e(0,.4),e(.601,1.001)], [e(0,2)])==[]


def test_contiguous_known_spans_allow_gap_and_input_is_unchanged():
    events=[e(0,.4),e(.5,.9)]
    assert len(sustained_events(events,[e(0,.45),e(.45,1)]))==1
    assert events==[e(0,.4),e(.5,.9)]


def test_separate_parent_calls_cannot_merge_short_boundary_fragments():
    assert sustained_events([e(0,.4)], [e(0,.4)])==[]
    assert sustained_events([e(.4,.8)], [e(.4,.8)])==[]


def test_invalid_overlapping_events_rejected():
    with pytest.raises(ValueError):
        sustained_events([e(0,1),e(.5,2)], [e(0,3)])


def test_review_search_range_ignores_unknown_and_nonfinite_map_values():
    from scripts.summarize_sustained_assessment import finite_query_times
    rows=[dict(reference_seconds="1",query_seconds=x) for x in ("", "nan", "inf", "3")]
    assert finite_query_times(rows,0,2)==[3.]
