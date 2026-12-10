#!/usr/bin/env python3
"""V28 independent PPO run for pure forward or backward straight-line expert."""
import functools,hashlib,json,shutil,sys,time
from pathlib import Path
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
EXPECTED={'forward':('4fe90d0f644f5917eec9ba9816e77d82552fe978f1368e0070ba3fac86c90178',8192000,
     'outputs/3050ti_v18_path_control/checkpoints/000012288000'),
          'backward':('12c52f49399485574b3c1c473c9f2914d1400d9ae3b11250647e38a4d79d5c05',12288000,
     'outputs/3050ti_v27_history_robust/checkpoints/000009216000')}

def main():
    if len(sys.argv)!=2 or sys.argv[1] not in EXPECTED:raise ValueError('Use forward or backward')
    skill=sys.argv[1];sha,target,source_rel=EXPECTED[skill]
    source=ROOT/source_rel
    output=ROOT/f'outputs/3050ti_v28_{skill}'
    src=ROOT/'training/classroom_environment.py'
    if hashlib.sha256(src.read_bytes()).hexdigest()!=sha:
        raise RuntimeError(f'V28 {skill} environment SHA mismatch')
    if not (source/'ppo_network_config.json').is_file():raise FileNotFoundError(source)
    cfg=json.loads((ROOT/f'configs/train_3050ti_v28_{skill}.json').read_text())
    ppo=dict(cfg['ppo'])
    assert cfg['warm_start_checkpoint']==source_rel and ppo['num_timesteps']==target
    assert ppo['num_envs']==64 and ppo['num_evals']==5
    if output.exists():raise FileExistsError(str(output))
    if shutil.disk_usage(output.parent).free<1_500_000_000:raise ValueError('Need at least 1.5GB free')
    if not all(x.platform=='gpu' for x in jax.devices()):raise RuntimeError('CUDA GPU required')
    # Verify source actually belongs to a complete prior training run.
    old_output=source.parents[1]
    old=json.loads((old_output/'progress.json').read_text())
    assert old.get('complete') is True and str(source) in old.get('checkpoints',[])
    output.mkdir(parents=True)
    plan=dict(skill=skill,ppo=ppo,output=str(output),warm_start_from=str(source),
              new_samples=target,from_random_weights=False,optimizer_state_restored=False,
              simulator_state_restored=False,curriculum_reset_to_zero=True,
              virtual_harness_used=False,evaluator_modified=False,physical_robot_use_authorized=False)
    (output/'run_config.json').write_text(json.dumps(plan,indent=2)+'\n')
    (output/'policy_contract.json').write_bytes((ROOT/'configs/policy_contract.json').read_bytes())
    env,eval_env=ClassroomEnv(),ClassroomEnv(evaluation=True)
    net=dict(cfg['network']);net['activation']=jax.nn.silu
    factory=functools.partial(networks.make_ppo_networks,**net)
    serial=safe_config(checkpoint.network_config(env.observation_size,env.action_size,True,factory))
    frozen={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for folder in ('training','configs','tools','vendor')
        for f in (ROOT/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts}
    start=time.monotonic()
    progress=dict(complete=False,checkpoints=[],actual_new_actor_samples=0,
        restored_from=str(source),planned_new_samples=target,skill=skill,
        from_random_weights=False,optimizer_state_restored=False,simulator_state_restored=False)
    def log(steps,metrics):
        row=dict(steps=int(steps),elapsed_seconds=time.monotonic()-start,
            **{k:float(np.asarray(v)) for k,v in metrics.items()})
        if not all(np.isfinite(v) for v in row.values()):raise ValueError('Nonfinite training metric')
        with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print('MINIDUCK_V28',skill,int(steps),'elapsed_s',round(row['elapsed_seconds']),flush=True)
    def save(steps,make_policy,params):
        if not steps:return
        for name,digest in frozen.items():
            if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Source changed during training: '+name)
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)):
            raise ValueError('Nonfinite policy parameter')
        checkpoint.save(output/'checkpoints',int(steps),params,serial)
        progress['checkpoints'].append(str(output/'checkpoints'/f'{int(steps):012d}'))
        progress['actual_new_actor_samples']=int(steps)
        (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    try:
        with contact_physics(env):
            train.train(environment=env,eval_env=eval_env,network_factory=factory,
                wrap_env_fn=wrap_consistent,randomization_fn=classroom_randomize,
                progress_fn=log,policy_params_fn=save,
                restore_checkpoint_path=str(source),restore_value_fn=True,**ppo)
        if progress['actual_new_actor_samples']!=target or len(progress['checkpoints'])!=4:
            raise RuntimeError('Incomplete samples/checkpoints')
        progress['complete']=True
    except BaseException as exc:
        progress['error']=f'{type(exc).__name__}: {exc}'
        raise
    finally:
        (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
if __name__=='__main__':main()
