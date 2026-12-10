"""Student training: always initializes actor, critic and normalizer from zero."""
import argparse
from contextlib import nullcontext
import functools
import hashlib
import json
from pathlib import Path
import shutil
import time
import jax
import numpy as np
from brax.training.agents.ppo import checkpoint, networks, train
from classroom_paths import ROOT
from checkpoint_compatibility import safe_config
from curriculum_reset.wrapping import wrap_consistent
from classroom_environment import ClassroomEnv, classroom_randomize
from stability_contact import contact_physics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/train_scratch.json')
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--seed',type=int,default=20261028)
    args = parser.parse_args()
    settings = json.loads(args.config.read_text())
    ppo = settings['ppo']
    ppo['seed'] = args.seed
    if args.smoke:
        ppo.update(num_envs=32,num_eval_envs=2,batch_size=8,num_minibatches=4,
            num_updates_per_batch=1,num_timesteps=1280,num_evals=1,episode_length=8,
            log_training_metrics=True,training_metrics_steps=1280)
    output = args.output.resolve()
    plan = dict(ppo=ppo,from_random_weights=True,restore_checkpoint_path=None,
        teacher_model_used=False,teacher_replay_used=False,output=str(output),
        end_to_end_learning_success_validated=False,hardware_access=False)
    if args.plan:
        print(json.dumps(plan,indent=2))
        return
    if not all(d.platform=='gpu' for d in jax.devices()):
        raise ValueError('Training requires a GPU; run doctor and preflight first')
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists() or shutil.disk_usage(output.parent).free<1500000000:
        raise ValueError('Use a new output directory with at least 1.5GB free')
    output.mkdir()
    (output/'run_config.json').write_text(json.dumps(plan,indent=2)+'\n')
    env, eval_env = ClassroomEnv(),ClassroomEnv(evaluation=True)
    network = dict(settings['network'])
    network['activation'] = jax.nn.silu
    factory = functools.partial(networks.make_ppo_networks,**network)
    serialized = safe_config(checkpoint.network_config(env.observation_size,env.action_size,True,factory))
    contract = json.loads((ROOT/'configs/policy_contract.json').read_text())
    (output/'policy_contract.json').write_text(json.dumps(contract,indent=2)+'\n')
    started = time.monotonic()
    progress = dict(complete=False,checkpoints=[],actual_new_actor_samples=0,from_random_weights=True)
    frozen = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('training','configs','tools','vendor')
        for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    def logging(steps,metrics):
        row = dict(steps=int(steps),elapsed_seconds=time.monotonic()-started,
            **{k:float(np.asarray(v)) for k,v in metrics.items()})
        if not all(np.isfinite(v) for v in row.values()):
            raise ValueError('Nonfinite training metrics')
        with (output/'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
        print('MINIDUCK_PPO',steps,'elapsed_s',round(row['elapsed_seconds']),flush=True)
    def retain(steps,make_policy,params):
        if not steps:
            return
        for path,sha in frozen.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=sha:
                raise ValueError('Source modified during training')
        if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)):
            raise ValueError('Nonfinite checkpoint')
        checkpoint.save(output/'checkpoints',int(steps),params,serialized)
        progress['checkpoints'].append(str(output/'checkpoints'/f'{int(steps):012d}'))
        progress['actual_new_actor_samples']=int(steps)
        (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
    try:
        with contact_physics(env):
            train.train(environment=env,eval_env=eval_env,network_factory=factory,wrap_env_fn=wrap_consistent,
                randomization_fn=classroom_randomize,progress_fn=logging,policy_params_fn=retain,
                restore_checkpoint_path=None,restore_value_fn=False,**ppo)
        if progress['actual_new_actor_samples']!=ppo['num_timesteps']:
            raise ValueError('Training sample count differs from plan')
        progress['complete']=True
    except BaseException as error:
        progress['error']=f'{type(error).__name__}: {error}'
        raise
    finally:
        (output/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')


if __name__=='__main__':
    main()
