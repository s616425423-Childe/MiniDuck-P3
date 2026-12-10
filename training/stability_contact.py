"""Scoped training-only contact-history family copied from the checked MJX law."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco.mjx._src import support
import numpy as np

from heading_transfer import environment as heading
from portable_evidence import checked_bank, checked_evidence
from plant_checks.models import FIELDS
from stability_priority.environment import mixture_randomize


def derived_bank():
    values, _ = checked_bank()
    result = {name:np.array(value,copy=True) for name,value in values.items()}
    for field,column in (('actuator_gainprm',0),('actuator_biasprm',1)):
        result[field][:,:,column]=(result[field][:,:,column].astype(np.float64)*1.5).astype(result[field].dtype)
    return {name:jp.asarray(value) for name,value in result.items()}


def contact_randomize(model,rng):
    randomized,axes=mixture_randomize(model,rng)
    bank=derived_bank()
    chosen=jax.vmap(lambda key:jax.random.uniform(jax.random.fold_in(key,3021))<.25)(rng)
    index=jax.vmap(lambda key:jax.random.randint(jax.random.fold_in(key,3022),(),0,6))(rng)
    values={}
    for name in FIELDS:
        current=getattr(randomized,name)
        values[name]=jp.where(chosen.reshape((len(rng),)+(1,)*(current.ndim-1)),bank[name][index],current)
    return randomized.tree_replace(values),axes


def contact_advance(model,data,received,n_substeps,feet,floor,knees,qaddr,dof,peaks):
    weight=jp.sum(model.body_mass)*jp.linalg.norm(model.opt.gravity)
    def substep(current,_):
        forces,indices=support.contact_force_dim(model,current,3)
        pairs=current.contact.geom[indices]
        normal=jp.maximum(forces[:,0],0.)
        loads=jp.stack([jp.sum(normal*(((pairs[:,0]==foot)&(pairs[:,1]==floor))|
            ((pairs[:,1]==foot)&(pairs[:,0]==floor)))) for foot in feet])
        widths=peaks*jp.clip(loads/(.25*weight),0.,1.)
        target=received.at[knees].set(jp.clip(current.ctrl[knees],received[knees]-widths,received[knees]+widths))
        resistance=-jp.clip(20.*(current.qpos[qaddr]-1.5-.015),0.,.7)
        applied=current.qfrc_applied.at[dof].set(resistance)
        return mjx.step(model,current.replace(ctrl=target,qfrc_applied=applied)),None
    return jax.lax.scan(substep,data,(),n_substeps)[0]


@contextmanager
def contact_physics(env):
    evidence=checked_evidence()
    original=heading.mjx_env
    gain_rows=derived_bank()['actuator_gainprm'][:,:,0]
    knees=jp.asarray([env.mj_model.actuator(side+'_knee').id for side in ('left','right')])
    qaddr=int(env.mj_model.joint('left_knee').qposadr[0])
    dof=int(env.mj_model.joint('left_knee').dofadr[0])
    def step(model,data,target,n_substeps):
        selected=jp.any(jp.all(model.actuator_gainprm[None,:,0]==gain_rows,axis=1))
        previous=jp.where(data.time==0,target,data.ctrl)
        return jax.lax.cond(selected,
            lambda _:contact_advance(model,data.replace(ctrl=previous),target,n_substeps,
                env._feet_geom_id,env._floor_geom_id,knees,qaddr,dof,jp.array([.009,.015])),
            lambda _:original.step(model,data,target,n_substeps),operand=None)
    proxy=SimpleNamespace(State=original.State,step=step)
    with mock.patch.object(heading,'mjx_env',proxy):
        yield evidence
