"""Rehearse known deployment plant deviations without a high-lift objective."""

from pathlib import Path

import jax
import jax.numpy as jp
import numpy as np

from clearance_objective.terms import swing_profiles
from curriculum_reset.environment import ResetConsistentEnv
from heading_transfer.environment import transfer_config
from heading_transfer.protocol import sole_heights
from motion_objective.terms import axis_tracking, translation_heading_tracking
from official_headless.paths import activate
from phase_aligned.environment import ReferencePhaseView
from portable_evidence import checked_bank
from plant_checks.models import FIELDS

activate()
from playground.common import randomize


def configuration(parent, evaluation=False):
    cfg = transfer_config(Path(parent).parent.parent/'run_config.json', evaluation=evaluation)
    cfg.lin_vel_x, cfg.lin_vel_y, cfg.ang_vel_yaw = [-.08, .08], [-.10, .10], [-.45, .45]
    cfg.command_anchor_probability = .8
    cfg.command_rehearsal_probability = 1.
    cfg.command_rehearsal_maximum = [.08, .10, .45]
    cfg.randomization_initial_fraction = 1.
    cfg.roll_allowance_radians = float(np.deg2rad(8.))
    cfg.roll_ramp_steps = 1
    scales = cfg.reward_config.scales
    scales.alive, scales.imitation = 5., 2.
    scales.tracking_lin_vel, scales.tracking_ang_vel = 4., 4.
    scales.roll_stability, scales.action_rate = -.25, -.15
    return cfg


def mixture_randomize(model, rng, enabled=True):
    randomized, axes = randomize.domain_randomize(model, rng)
    if not enabled:
        return randomized, axes
    values, _ = checked_bank()
    # This is a development-condition curriculum, not physical identification
    # or a held-out evaluation. Each model stays fixed across episode resets.
    draw = jax.vmap(lambda key: jax.random.uniform(jax.random.fold_in(key, 1007)))(rng)
    indices = jax.vmap(lambda key: jax.random.randint(jax.random.fold_in(key, 1008), (), 0, 6))(rng)
    replacements, declarations = {}, {}
    for field in FIELDS:
        current = getattr(randomized, field)
        if getattr(axes, field) is None:
            current = jp.broadcast_to(current, (rng.shape[0], *current.shape))
        selected = jp.asarray(values[field])[indices]
        mask = (draw < .5).reshape((rng.shape[0],)+(1,)*(current.ndim-1))
        replacements[field] = jp.where(mask, selected, current)
        declarations[field] = 0
    return randomized.tree_replace(replacements), axes.tree_replace(declarations)


class StabilityPriorityEnv(ResetConsistentEnv):
    def __init__(self, parent, reference_probe, cfg=None, enabled=True):
        self.stability_enabled = enabled
        super().__init__(parent, reference_probe, cfg or configuration(parent))
        if enabled:
            self._profiles = jp.asarray(swing_profiles(np.asarray(self.PRM.frames[:, :, 32:34]) > .5))
            self.PRM = ReferencePhaseView(self.PRM, 15)

    def _get_termination(self, data):
        original = super()._get_termination(data)
        if not self.stability_enabled:
            return original
        gravity = -data.site_xmat[self._site_id, 2]
        cosine = jp.dot(gravity, self._home_gravity)/(jp.linalg.norm(gravity)*jp.linalg.norm(self._home_gravity))
        return original | (cosine < jp.cos(jp.deg2rad(45.)))

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        if not self.stability_enabled:
            return rewards
        command = info['command']
        active = jp.linalg.norm(command) > .01
        difference = jp.abs(self.PRM.commands-command)
        cell = jp.argmax(jp.all(difference == jp.min(difference, axis=0), axis=1))
        profile = self._profiles[cell, (info['imitation_i']+15)%40]
        expected_stance = info['current_reference_motion'][32:34] > .5
        swing = ~expected_stance
        heights = sole_heights(data, self._sole_vertices, self._sole_geometry, self._sole_partitions, self._floor_geom_id)
        desired = jp.maximum(.012*profile, .006)
        qualified = swing*(~contact)*contact[::-1]*jp.clip(jp.maximum(heights, 0.)/desired, 0., 1.)
        quality = jp.where(jp.any(swing), jp.sum(qualified)/jp.maximum(jp.sum(swing), 1), jp.mean(contact))
        multiplier = jp.where(active, quality, 1.)
        mean = jp.sum(info['tracking_velocity_window'], axis=0)/jp.maximum(info['tracking_velocity_count'], 1)
        yaw = jp.arctan2(data.site_xmat[self._site_id, 1, 0], data.site_xmat[self._site_id, 0, 0])
        rewards['imitation'] = jp.where(active, .5*jp.mean(contact == expected_stance)+.5*quality, 0.)
        rewards['tracking_lin_vel'] = axis_tracking(command, mean)*multiplier
        rewards['tracking_ang_vel'] = translation_heading_tracking(command,
            yaw-info['command_heading'], rewards['tracking_ang_vel'])*multiplier
        rewards['alive'] *= 1.-done.astype(jp.float32)
        return rewards
