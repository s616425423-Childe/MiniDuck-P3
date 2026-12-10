"""Bounded reference guidance plus command-axis/heading tracking,75/40 only."""

import jax.numpy as jp

from curriculum_reset.environment import ResetConsistentEnv
from motion_objective.terms import axis_tracking, bounded_pose_contact, translation_heading_tracking


class MotionObjectiveEnv(ResetConsistentEnv):
    def __init__(self, *args, objective_enabled=True, **kwargs):
        self.objective_enabled = objective_enabled
        super().__init__(*args, **kwargs)
        scales = self._config.reward_config.scales
        if (scales.imitation, scales.tracking_lin_vel, scales.tracking_ang_vel) != (1., 2.5, 6.):
            raise ValueError("This independent objective retains the declared outer reward weights")

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        if not self.objective_enabled:
            return rewards
        mean = jp.sum(info["tracking_velocity_window"], axis=0)/jp.maximum(info["tracking_velocity_count"], 1)
        yaw = jp.arctan2(data.site_xmat[self._site_id, 1, 0], data.site_xmat[self._site_id, 0, 0])
        rewards["imitation"] = bounded_pose_contact(info["command"], self.get_actuator_joints_qpos(data.qpos),
            info["current_reference_motion"], contact)
        rewards["tracking_lin_vel"] = axis_tracking(info["command"], mean)
        rewards["tracking_ang_vel"] = translation_heading_tracking(info["command"],
            yaw-info["command_heading"], rewards["tracking_ang_vel"])
        return rewards
