"""Check package, backend, geometry and training ABI without external paths."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import jax
import mujoco
import numpy as np
from classroom_paths import ROOT, check_data
from official_headless.paths import MODEL, verify_sources
from classroom_environment import ClassroomEnv
from portable_evidence import checked_bank, checked_evidence


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-gpu',action='store_true')
    args=parser.parse_args()
    verify_sources()
    for relative in json.loads((ROOT/'data.lock.json').read_text()):
        check_data(ROOT/relative)
    forbidden=[p for p in ROOT.rglob('*') if p.is_file() and (
        p.suffix in ('.onnx','.pt','.pth','.safetensors') or p.name=='manifest.ocdbt')
        and not any(x in p.relative_to(ROOT).parts for x in ('outputs','student_models'))]
    if forbidden:
        raise ValueError('Pretrained weights must not be distributed: '+str(forbidden[:3]))
    model=mujoco.MjModel.from_xml_path(str(MODEL))
    env=ClassroomEnv()
    for field in ('body_mass','body_inertia','body_ipos','qpos0','jnt_range',
                  'actuator_gainprm','actuator_biasprm','actuator_forcerange'):
        np.testing.assert_array_equal(getattr(model,field),getattr(env.mj_model,field))
    bank,_=checked_bank()
    checked_evidence()
    if (model.nu!=10 or model.nq!=17 or env.observation_size!={'state':(75,),'privileged_state':(175,)}):
        raise ValueError('Robot ABI mismatch')
    devices=[str(d) for d in jax.devices()]
    if args.require_gpu and not all(d.platform=='gpu' for d in jax.devices()):
        raise ValueError('JAX is not using a GPU')
    result=dict(complete=True,python=platform.python_version(),devices=devices,model_actions=model.nu,
        actor=75,critic=175,plant_models=len(bank['body_mass']),
        robot_model_path=str(MODEL),no_teacher_weights=True,hardware_access=False,
        versions={n:metadata.version(n) for n in ('jax','jaxlib','brax','mujoco','mujoco-mjx','numpy','onnxruntime')})
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
