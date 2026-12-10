"""Validate a classroom package with only Python's standard library."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
manifest=ROOT/'release_checksums.json'
if not manifest.exists():
    raise SystemExit('Release checksum manifest is missing')
values=json.loads(manifest.read_text())
for relative,expected in values.items():
    path=ROOT/relative
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit('FAILED: '+relative)
for path in ROOT.rglob('*'):
    parts=path.relative_to(ROOT).parts
    if any(name in parts for name in ('outputs','student_models','policy_backups','.git')):
        continue
    if path.is_symlink():
        raise SystemExit('External/symlink dependency is forbidden: '+str(path))
    if path.is_file() and (path.suffix in ('.onnx','.pt','.pth','.safetensors') or path.name=='manifest.ocdbt'):
        raise SystemExit('Unexpected policy weights in distributed package: '+str(path))
print(f'OK: {len(values)} files verified; no distributed policy weights or symlinks.')
