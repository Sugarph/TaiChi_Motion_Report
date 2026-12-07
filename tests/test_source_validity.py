import numpy as np
import pytest
from scripts.source_validity import native_bounds, support_status


def arrays(n=40):
    raw=np.ones((n,3),bool);interp=raw.copy();smooth=raw.copy();smooth[:4]=False;smooth[-4:]=False
    return raw,interp,smooth


def test_nine_frame_support_and_clean_sides():
    lo,hi=native_bounds(*arrays())
    hits=[i for i in range(4,36) if lo[i]<20<=hi[i]]
    assert hits==list(range(16,24))
    t=np.arange(40)*.05
    assert support_status(t,lo,hi,[.75],[20])=='clear'
    assert support_status(t,lo,hi,[.8],[20])=='cut'
    assert support_status(t,lo,hi,[1.2],[20])=='clear'


def test_one_frame_interpolation_extends_dependency():
    raw,interp,smooth=arrays();raw[19,0]=False
    lo,hi=native_bounds(raw,interp,smooth)
    assert hi[15]==20
    assert support_status(np.arange(40)*.05,lo,hi,[.75],[20])=='cut'


def test_unjustified_interpolation_or_smoothing_rejected():
    raw,interp,smooth=arrays();raw[18:20,0]=False
    with pytest.raises(ValueError):native_bounds(raw,interp,smooth)
    raw,interp,smooth=arrays();interp[20,0]=False
    with pytest.raises(ValueError):native_bounds(raw,interp,smooth)


def test_sampling_bracket_nonmonotonic_envelope_unknown_and_no_cut():
    lo,hi=native_bounds(*arrays());t=np.arange(40)*.05
    assert support_status(t,lo,hi,[.76],[20])=='cut'
    assert support_status(t,lo,hi,[1.5,.5],[20])=='cut'
    assert support_status(t,lo,hi,[.5,1.5],[])=='clear'
    assert support_status(t,lo,hi,[np.nan,.5],[20])=='unknown'
    assert support_status(t,lo,hi,[-.1],[20])=='unknown'
    assert support_status(t,lo,hi,[0],[20])=='unknown'
