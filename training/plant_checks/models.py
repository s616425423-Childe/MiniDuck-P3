"""Physics/reference hypotheses copied from reviewed native diagnostics.

No hardware access. Sources and extraction boundaries: origins.json.
"""

import hashlib
import json
from pathlib import Path
import jax.numpy as jp
import mujoco
import numpy as np
from offline_checks.native_components import sole_heights, sole_vertices

JOINTS = [side + "_" + name for side in ("left", "right")
    for name in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]

FIELDS = ('geom_friction', 'body_mass', 'body_inertia', 'body_ipos',
          'dof_frictionloss', 'dof_damping', 'dof_armature', 'qpos0',
          'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange')

SCHEMA = 'miniduck_training_plant_rehearsal_v1'

def fingerprint(values):
    result = hashlib.sha256()
    for name in FIELDS:
        result.update(name.encode('ascii'))
        result.update(np.ascontiguousarray(values[name]).tobytes())
    return result.hexdigest()

def load_bank(path, expected_sha256, model):
    path = Path(path)
    actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or actual_sha256 != expected_sha256):
        raise ValueError('Training-plant bank SHA256 mismatch')
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(FIELDS) | {'metadata_json'}:
            raise ValueError('Need exactly the complete physical fields and metadata')
        text = archive['metadata_json']
        if text.shape != () or text.dtype.kind not in ('U', 'S'):
            raise ValueError('Plant metadata must be a scalar JSON string')
        metadata = json.loads(text.item())
        indices = metadata.get('source_indices', [])
        source_count = metadata.get('source_sample_count')
        kind = metadata.get('source_kind')
        prospective = kind == 'verified_prospective_training_plants'
        if (metadata.get('schema') != SCHEMA
                or kind not in ('verified_training_plants', 'verified_prospective_training_plants')
                or type(source_count) is not int or not 16 <= source_count <= 512
                or not 2 <= len(indices) <= 32 or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < source_count for i in indices)
                or metadata.get('fields') != list(FIELDS)
                or metadata.get('source_case_counts') != [12] * len(indices)
                or metadata.get('fresh_holdout_used') is not False):
            raise ValueError('Need unique, verified development plants with all six directions and both phases')
        if prospective and (metadata.get('physical_parameters_identified') is not False
                or metadata.get('prospective_reference_range_rad') != .1
                or metadata.get('nonreference_fields_unchanged') is not True
                or not isinstance(metadata.get('source_report_sha256'), str)
                or len(metadata['source_report_sha256']) != 64):
            raise ValueError('Prospective models need explicit bounded, noncalibration provenance')
        base = {name: np.asarray(getattr(model, name)) for name in FIELDS}
        if metadata.get('base_model_sha256') != fingerprint(base):
            raise ValueError('Plant bank belongs to a different nominal physical model')
        values = {}
        for name in FIELDS:
            array = archive[name]
            if (array.shape != (len(indices), *base[name].shape)
                    or array.dtype != base[name].dtype
                    or array.dtype.kind != 'f' or not np.isfinite(array).all()):
                raise ValueError('Invalid plant field shape, dtype or values: ' + name)
            values[name] = np.array(array, copy=True)
        digests = [fingerprint({name: values[name][i] for name in FIELDS}) for i in range(len(indices))]
        if metadata.get('plant_field_sha256') != digests:
            raise ValueError('Plant field identities differ from the reviewed source')
    return {name: jp.asarray(value) for name, value in values.items()}, metadata

PLANT_FIELDS = ("geom_friction", "body_mass", "body_inertia", "body_ipos",
                "dof_frictionloss", "dof_damping", "dof_armature", "qpos0",
                "actuator_gainprm", "actuator_biasprm", "actuator_forcerange")

def apply_training_plant(model, values, reset_clearance):
    if set(values) != set(PLANT_FIELDS) or not 0. <= reset_clearance <= .01:
        raise ValueError("Need the complete plant and bounded training reset clearance")
    for name in PLANT_FIELDS:
        array = np.asarray(values[name])
        target = getattr(model, name)
        if target.shape != array.shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid training plant field: {name}")
        target[:] = array
    # Reproduce training's geometric reset clearance on the randomized plant.
    # Joint home commands are untouched; only the floating root starts higher.
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    model.key_qpos[0, 2] += reset_clearance - np.min(sole_heights(data, sole_vertices(model)))

GAINS = (1., 1.5, 2.)

FRICTIONS = (1., 2., 4., 6.)

def apply_actuation(model, gain, friction):
    if gain not in GAINS or friction not in FRICTIONS:
        raise ValueError('Only the declared exploratory grid is supported')
    if not np.allclose(model.actuator_biasprm[:, 1], -model.actuator_gainprm[:, 0]):
        raise ValueError('Expected independent affine position servos')
    model.actuator_gainprm[:, 0] *= gain
    model.actuator_biasprm[:, 1] *= gain
    dofs = [model.joint(j).dofadr[0] for j in JOINTS]
    model.dof_frictionloss[dofs] *= friction

