"""Release-relative, hash-checked assets; no teacher home directory needed."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
DEPLOYMENT = ROOT/'deployment'


def check_data(path):
    path = Path(path).resolve()
    expected = json.loads((ROOT/'data.lock.json').read_text())[str(path.relative_to(ROOT))]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError('Frozen data changed: '+str(path))
    return actual
