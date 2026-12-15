#!/usr/bin/env python3
"""Research-only weight warm-start PPO from verified handoff checkpoint.
Not an exact mid-training continuation: optimizer/RNG/simulator state restart.
"""
import argparse,functools,hashlib,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
sys.path[:0]=[str(ROOT/p) for p in ('vendor','training','tools')]
import jax,numpy as np
from brax.training.agents.ppo import checkpoint,networks,train
from checkpoint_compatibility import safe_config
from curriculum_reset.wrapping import wrap_consistent
from classroom_environment import ClassroomEnv,classroom_randomize
from stability_contact import contact_physics

SKILLS={
 'base':('experiments/v18/patch/training/classroom_environment.py','outputs/3050ti_v18_path_control/checkpoints/000012288000'),
 'left':('experiments/v22/patch/classroom_environment_left.py','outputs/3050ti_v22_left/checkpoints/000008192000'),
 'forward':('experiments/v28/patch/classroom_environment_forward.py','outputs/3050ti_v28_forward/checkpoints/000006144000'),
 'realservo':('experiments/v29/patch/classroom_environment_realservo.py','outputs/3050ti_v28_forward/checkpoints/000006144000'),
}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--skill',required=True,choices=SKILLS)
 ap.add_argument('--samples',type=int,default=2048000)
 ap.add_argument('--output',type=Path,required=True)
 ap.add_argument('--seed',type=int,default=20270101)
 args=ap.parse_args()
 expected_src,src_rel=SKILLS[args.skill]
 src=ROOT/'training/classroom_environment.py'
 if sha(src)!=sha(ROOT/expected_src):raise SystemExit('Wrong skill code. Run python scripts/prepare_skill.py --skill '+args.skill)
 meta=ROOT/'outputs/handoff_active_skill.json'
 if not meta.exists() or json.loads(meta.read_text()).get('skill')!=args.skill:raise SystemExit('Need prepare_skill first')
 cp=ROOT/src_rel
 if not (cp/'ppo_network_config.json').is_file():raise SystemExit('Missing actual PPO checkpoint: '+str(cp))
 cfg=json.loads((ROOT/'configs/handoff_active_train.json').read_text());ppo=dict(cfg['ppo'])
 if args.samples<1 or args.samples%1024!=0:raise SystemExit('samples must be a positive multiple of 1024')
 ppo['num_timesteps']=args.samples; ppo['num_evals']=3;ppo['seed']=args.seed
 out=(ROOT/args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
 if out.exists():raise SystemExit('Output exists; will not overwrite: '+str(out))
 if ROOT not in out.parents:raise SystemExit('Output must be inside project')
 if not any(d.platform=='gpu' for d in jax.devices()):raise SystemExit('CUDA GPU not available')
 env,eval_env=ClassroomEnv(),ClassroomEnv(evaluation=True)
 net=dict(cfg['network']);net['activation']=jax.nn.silu
 fac=functools.partial(networks.make_ppo_networks,**net)
 serial=safe_config(checkpoint.network_config(env.observation_size,env.action_size,True,fac))
 assert env.observation_size['state']==75 and env.action_size==10
 out.mkdir(parents=True)
 plan=dict(skill=args.skill,output=str(out),restored_from=str(cp),new_actor_samples_planned=args.samples,
           from_random_weights=False,optimizer_state_restored=False,simulator_state_restored=False,
           actuator_dynamics_context=("v29_realservo" if args.skill=="realservo" else "legacy_contact_physics"),
           source_sha256=sha(src),ppo=ppo)
 (out/'run_config.json').write_text(json.dumps(plan,indent=2)+'\n')
 (out/'policy_contract.json').write_bytes((ROOT/'configs/policy_contract.json').read_bytes())
 progress=dict(complete=False,checkpoints=[],actual_new_actor_samples=0,restored_from=str(cp),from_random_weights=False)
 start=time.monotonic()
 frozen=sha(src)
 def log(steps,metrics):
  values={k:float(np.asarray(v)) for k,v in metrics.items()}
  if not all(np.isfinite(x) for x in values.values()):raise ValueError('Nonfinite training metrics')
  with (out/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(steps=int(steps),elapsed_seconds=time.monotonic()-start,**values))+'\n')
  print('TEAM_WARMSTART',args.skill,int(steps),flush=True)
 def save(steps,make_policy,params):
  if not steps:return
  if sha(src)!=frozen:raise RuntimeError('Training source changed during run')
  if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(params)):raise ValueError('Nonfinite checkpoint')
  checkpoint.save(out/'checkpoints',int(steps),params,serial)
  progress['checkpoints'].append(str(out/'checkpoints'/f'{int(steps):012d}'))
  progress['actual_new_actor_samples']=int(steps)
  (out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
 try:
  if args.skill == "realservo":
   from classroom_environment import servo_dynamics
   physics_context = servo_dynamics(env)
  else:
   physics_context = contact_physics(env)
  with physics_context:
   train.train(environment=env,eval_env=eval_env,network_factory=fac,
      wrap_env_fn=wrap_consistent,randomization_fn=classroom_randomize,
      progress_fn=log,policy_params_fn=save,
      restore_checkpoint_path=str(cp),restore_value_fn=True,**ppo)
  progress['complete']=progress['actual_new_actor_samples']==args.samples
  if not progress['complete']:raise RuntimeError('PPO reported fewer samples than requested')
 except BaseException as exc:
  progress['error']=f'{type(exc).__name__}: {exc}'
  raise
 finally:(out/'progress.json').write_text(json.dumps(progress,indent=2)+'\n')
 print('SUCCESS:',out)
if __name__=='__main__':main()
