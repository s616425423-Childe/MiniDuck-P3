#!/usr/bin/env python3
"""V22 independent skill PPO; V18 warm-start and original evaluator."""
import argparse
from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOTPATH=Path.home()/'miniducktraining_classroom'
sys.path[:0]=[str(ROOTPATH/p) for p in ('vendor','training','tools')]
import jax
import numpy as np
from brax.training.agents.ppo import checkpoint,networks,train
from classroom_paths import ROOT
from checkpoint_compatibility import safe_config
from curriculum_reset.wrapping import wrap_consistent
from classroom_environment import ClassroomEnv,classroom_randomize
from stability_contact import contact_physics


SOURCE=ROOT/'outputs/3050ti_v18_path_control/checkpoints/000012288000'
TARGET=16384000
SOURCE_HASHES={'backward': 'ea1f2f9c0be10a7a4b0f7ed560f1eccc304158b10e35b229c8588cab1d16a10c', 'left': 'df56b0de702e47231123ea90f8324e63791cf2040ad657e94f55905a9e637010'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--plan',action='store_true',help='Only print the short training plan')
    ap.add_argument('--skill',required=True,choices=['backward','left'])
    args=ap.parse_args()
    skill=args.skill
    OUTPUT=ROOT/f'outputs/3050ti_v22_{skill}'
    CONFIG=ROOT/f'configs/train_3050ti_v22_{skill}.json'
    settings=json.loads(CONFIG.read_text())
    ppo=dict(settings['ppo'])
    if (int(ppo['num_timesteps'])!=TARGET or int(ppo['num_envs'])!=64
            or int(ppo['num_evals'])!=5 or int(ppo['batch_size'])*int(ppo['num_minibatches'])%64):
        raise ValueError('Unexpected V22 specialist PPO plan')
    if str(settings['warm_start_checkpoint']) != str(SOURCE.relative_to(ROOT)):
        raise ValueError('Checkpoint config path mismatch')
    if not SOURCE.is_dir() or not (SOURCE/'ppo_network_config.json').is_file():
        raise ValueError('V18 source checkpoint missing or incomplete: '+str(SOURCE))
    prior_run=ROOT/'outputs/3050ti_v18_path_control/progress.json'
    if not prior_run.is_file():
        raise ValueError('V18 progress.json missing')
    prior=json.loads(prior_run.read_text())
    if not prior.get('complete') or str(SOURCE) not in prior.get('checkpoints',[]):
        raise ValueError('V18 final checkpoint not found in the completed V18 progress')
    plan=dict(ppo=ppo,output=str(OUTPUT),warm_start_from=str(SOURCE),
              new_samples=TARGET,from_random_weights=False,
              optimizer_state_restored=False,simulator_state_restored=False,
              curriculum_reset_to_zero=True,reference_action_guidance_weight=0.,
              experimental_sole_orientation_reward=True,
              experimental_reference_matching=True, specialist=skill,training_command_axis_probabilities=settings['experimental_command_axis_probabilities'],
              multi_axis_reward=True,virtual_harness_used=False,
              experimental_objective=True,hardware_access=False)
    if args.plan:
        print(json.dumps(plan,indent=2)); return
    current=ROOT/'training/classroom_environment.py'
    if hashlib.sha256(current.read_bytes()).hexdigest()!=SOURCE_HASHES[skill]:
        raise ValueError('Wrong active V22 specialist environment source; refusing train')
    if OUTPUT.exists():
        raise ValueError('Output already exists, refusing to overwrite: '+str(OUTPUT))
    if shutil.disk_usage(OUTPUT.parent).free<1500000000:
        raise ValueError('At least 1.5 GB free required')
    if not all(d.platform=='gpu' for d in jax.devices()):
        raise ValueError('CUDA GPU required')
    OUTPUT.mkdir(parents=True)
    (OUTPUT/'run_config.json').write_text(json.dumps(plan,indent=2)+'\n')
    env,eval_env=ClassroomEnv(),ClassroomEnv(evaluation=True)
    network=dict(settings['network']); network['activation']=jax.nn.silu
    factory=functools.partial(networks.make_ppo_networks,**network)
    serialized=safe_config(checkpoint.network_config(
        env.observation_size,env.action_size,True,factory))
    (OUTPUT/'policy_contract.json').write_bytes(
        (ROOT/'configs/policy_contract.json').read_bytes())
    frozen={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in ('training','configs','tools','vendor')
            for p in (ROOT/folder).rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    started=time.monotonic()
    progress=dict(complete=False,checkpoints=[],actual_new_actor_samples=0,
                  restored_from=str(SOURCE),from_random_weights=False,
                  optimizer_state_restored=False,simulator_state_restored=False,
                  curriculum_reset_to_zero=True,planned_new_samples=TARGET)
    def logging(steps,metrics):
        row=dict(steps=int(steps),elapsed_seconds=time.monotonic()-started,
                 **{k:float(np.asarray(v)) for k,v in metrics.items()})
        if not all(np.isfinite(v) for v in row.values()):
            raise ValueError('Nonfinite training metric')
        with (OUTPUT/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print('MINIDUCK_V22_'+skill.upper(),int(steps),
              'elapsed_s',round(row['elapsed_seconds']),flush=True)
    def retain(steps,make_policy,params):
        if not steps: return
        for path,sha in frozen.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
                raise ValueError('Source modified during training: '+path)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)):
            raise ValueError('Nonfinite checkpoint')
        checkpoint.save(OUTPUT/'checkpoints',int(steps),params,serialized)
        progress['checkpoints'].append(str(OUTPUT/'checkpoints'/f'{int(steps):012d}'))
        progress['actual_new_actor_samples']=int(steps)
        (OUTPUT/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    try:
        with contact_physics(env):
            train.train(environment=env,eval_env=eval_env,network_factory=factory,
                        wrap_env_fn=wrap_consistent,
                        randomization_fn=classroom_randomize,
                        progress_fn=logging,policy_params_fn=retain,
                        restore_checkpoint_path=str(SOURCE),restore_value_fn=True,
                        **ppo)
        if progress['actual_new_actor_samples']!=TARGET:
            raise ValueError('Training sample count differs from V22 16.384M plan')
        progress['complete']=True
    except BaseException as error:
        progress['error']=f'{type(error).__name__}: {error}'
        raise
    finally:
        (OUTPUT/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')


if __name__=='__main__':
    main()
