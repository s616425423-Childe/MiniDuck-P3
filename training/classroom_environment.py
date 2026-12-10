"""Random-weight curriculum converging to the teacher's final task.

No pretrained actor, teacher rollout or teacher action loss is used.
This curriculum is a new, not yet end-to-end validated learning experiment.
"""
import jax.numpy as jp
from classroom_paths import DATA
from official_headless.episode_logging import KEEP
from stability_priority.environment import configuration
from stability_recovery import StraightRecoveryEnv
from motion_objective.terms import bounded_pose_contact, axis_tracking


def curriculum_config(evaluation=False):
    cfg = configuration(DATA/'parent/checkpoints/parent',evaluation=evaluation)
    cfg.randomization_initial_fraction = .1
    cfg.randomization_ramp_steps = 100000
    cfg.roll_ramp_steps = 25000
    return cfg


class ClassroomEnv(StraightRecoveryEnv):
    def __init__(self,evaluation=False):
        super().__init__(DATA/'parent/checkpoints/parent',DATA/'reference',curriculum_config(evaluation))

    def _scheduled_command(self,info):
        command = super()._scheduled_command(info)
        # Six signs are sampled from the start; no later skill overwrites.
        age = info[KEEP]['transfer_steps']
        scale = .7+.3*jp.clip(age/25000.,0.,1.)
        return command*scale

    def _physical_model(self,info):
        model = super()._physical_model(info)
        age = info[KEEP]['transfer_steps']
        # At the final curriculum stage use the exact sampled bytes. This also
        # keeps the checked gain-row cohort discriminator active after ramping.
        final = age >= self._config.randomization_ramp_steps
        return model.tree_replace({name:jp.where(final,getattr(self.mjx_model,name),getattr(model,name))
            for name in self._nominal_properties})

    def _get_reward(self,data,action,info,metrics,done,first_contact,contact):
        rewards = super()._get_reward(data,action,info,metrics,done,first_contact,contact)
        age = info[KEEP]['transfer_steps']
        blend = jp.clip((age-15000.)/35000.,0.,1.)
        pose = bounded_pose_contact(info['command'],self.get_actuator_joints_qpos(data.qpos),
            info['current_reference_motion'],contact)
        # Early exploration receives velocity gradient even before it discovers
        # a swing. Later the exact final contact/clearance multiplier takes over.
        mean = jp.sum(info['tracking_velocity_window'],axis=0)/jp.maximum(info['tracking_velocity_count'],1)
        linear = axis_tracking(info['command'],mean,minimum_width=.01)
        rewards['tracking_lin_vel'] = blend*rewards['tracking_lin_vel']+(1.-blend)*linear
        rewards['imitation'] = blend*rewards['imitation']+(1.-blend)*pose
        return rewards


def classroom_randomize(model,rng):
    # The physical curriculum reaches this exact final sampled mixture.
    from stability_contact import contact_randomize
    return contact_randomize(model,rng)
