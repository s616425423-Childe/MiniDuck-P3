"""Same development plants and test rows, hash-bound inside this release."""
import json
import mujoco
from mujoco import mjx
import numpy as np
from classroom_paths import DATA, check_data
from official_headless.paths import MODEL, verify_sources
from plant_checks.models import FIELDS, load_bank

BANK = DATA/'geometry_bank.npz'
BANK_SHA256 = 'dba808a47bbaa4359707352d3e07fb68331e5e553c98fadcc03fd31b78d595ec'


def checked_bank():
    verify_sources()
    values,metadata = load_bank(BANK,BANK_SHA256,mjx.put_model(mujoco.MjModel.from_xml_path(str(MODEL))))
    if len(metadata['source_indices']) != 6:
        raise ValueError('Need all six development plants')
    return {name:np.asarray(values[name]) for name in FIELDS},metadata


def checked_evidence():
    path = DATA/'plant_evidence.json'
    sha = check_data(path)
    evidence = json.loads(path.read_text())
    if len(evidence['conditions']) != 336 or evidence['physical_parameters_identified']:
        raise ValueError('Invalid development condition evidence')
    evidence.update(source_sha256={str(path):sha,str(BANK):check_data(BANK)},
        template_check=dict(checked=True,portable_frozen_extraction=True),
        limitations=['Known development conditions, not fresh hardware success rates',
            'Resistance/history are uncertainty hypotheses, not unique physical identification'])
    return evidence
