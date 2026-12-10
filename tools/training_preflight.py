"""Real reset/full-reset/step checks. No learning or real motor access."""
import argparse
import functools
import json
from pathlib import Path
import jax
import jax.numpy as jp
import numpy as np
from classroom_environment import ClassroomEnv, classroom_randomize
from curriculum_reset.wrapping import wrap_consistent
from stability_contact import contact_physics


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--envs',type=int,default=8)
    parser.add_argument('--steps',type=int,default=4)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    env=ClassroomEnv()
    if env.observation_size!={'state':(75,),'privileged_state':(175,)} or env.action_size!=10:
        raise ValueError('Wrong observation/action ABI')
    keys=jax.random.split(jax.random.PRNGKey(20261028),args.envs)
    with contact_physics(env):
        wrapped=wrap_consistent(env,episode_length=2,action_repeat=1,
            randomization_fn=functools.partial(classroom_randomize,rng=keys))
        state=jax.jit(wrapped.reset)(keys)
        step=jax.jit(wrapped.step)
        for _ in range(args.steps):
            state=step(state,jp.zeros((args.envs,10)))
            if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(state)):
                raise ValueError('Nonfinite environment state')
    result=dict(complete=True,devices=[str(d) for d in jax.devices()],envs=args.envs,
        transitions=args.envs*args.steps,actor_size=75,critic_size=175,hardware_access=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
