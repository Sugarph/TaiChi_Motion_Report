"""JSON-only adapter: retain the frozen study source and numerical implementation."""
import json
from pathlib import Path
import numpy as np
from scripts import local_assessment_experiment as study


def native_json(value):
    def encode(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(f'Unsupported JSON type: {type(x).__name__}')
    return json.loads(json.dumps(value, default=encode, allow_nan=False))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(native_json(value), indent=2, allow_nan=False)+'\n',
                    encoding='utf-8', newline='\n')


if __name__ == '__main__':
    study.save=save
    study.real_stage()
    save(study.OUT/'real_export_adapter.json', dict(adapter_sha256=study.sha(Path(__file__)),
        purpose='Convert NumPy scalar counters to JSON primitives only; frozen source hashes still verified',
        frozen_protocol_sha256=study.sha(study.OUT/'frozen_protocol.json')))
