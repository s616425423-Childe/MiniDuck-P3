"""Physics/reference hypotheses copied from reviewed native diagnostics.

No hardware access. Sources and extraction boundaries: origins.json.
"""

import hashlib
import json
from pathlib import Path
import tarfile

from classroom_paths import ROOT


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_template_sources(template, template_path, directory):
    """Only the nonexecuted training CLI may resolve to its verified archive."""
    index_path = directory/'source_snapshot_inventory.json'
    index = json.loads(index_path.read_text())
    if not index.get('complete') or index['source_reports_sha256'].get(str(template_path.resolve())) != digest(template_path):
        raise ValueError('Condition template differs from the verified pre-training snapshot')
    archive_path = Path(index['archive'])
    if digest(archive_path) != index['archive_sha256']:
        raise ValueError('Historical source archive changed')
    historical = []
    for source, expected in template['source_sha256'].items():
        if digest(source) == expected: continue
        # This evaluator never imports or executes the training CLI. All physics,
        # inference, reset and scoring sources must still match current bytes.
        if source != str(ROOT/'playground/open_duck_mini_v2/train_headless.py'):
            raise ValueError('Executed template dependency changed: '+source)
        member = index['archived_source_members'].get(source)
        if member is None or member['sha256'] != expected:
            raise ValueError('No exact archived training-entry source')
        with tarfile.open(archive_path, 'r:gz') as archive:
            saved = archive.extractfile(member['member'])
            if saved is None or hashlib.sha256(saved.read()).hexdigest() != expected:
                raise ValueError('Archived training-entry bytes do not match')
        historical.append(dict(source=source, sha256=expected, member=member['member']))
    return dict(checked=True, historical_nonexecuted_training_entry=historical,
        template_sha256=digest(template_path), index_path=str(index_path.resolve()),
        index_sha256=digest(index_path), archive_path=str(archive_path), archive_sha256=digest(archive_path),
        executed_dependencies_current=True)

def selected_conditions(template):
    rows = [r for r in template['results'] if r['profile'] == 'unchanged_nominal' or r['suite'] == 'standard'
        or (r.get('model') == 'existing_geometry_bank_5' and r['suite'] == 'low'
            and r['profile'] in ('bank_contact_history_equal', 'bank_contact_history_asymmetric'))]
    if len(rows) != 336: raise ValueError('Need all fixed 336 comparison conditions')
    return rows

