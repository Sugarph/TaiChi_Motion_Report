import numpy as np
import pytest
from scripts.export_local_assessment_real import native_json

def test_export_accepts_numpy_counts_without_changing_values():
    value=native_json({'count':np.int64(2),'flag':np.bool_(True),'value':np.float64(.25)})
    assert value=={'count':2,'flag':True,'value':.25}

def test_export_does_not_silently_replace_nonfinite_results():
    with pytest.raises(ValueError): native_json({'value':float('nan')})
