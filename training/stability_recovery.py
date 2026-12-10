"""A bounded correction for the measured12cm off-axis drift regression."""

from contextlib import contextmanager

from brax.training.agents.ppo import losses
import jax
import jax.numpy as jp

from heading_transfer.protocol import sole_heights
from motion_objective.terms import axis_tracking
from stability_priority.environment import StabilityPriorityEnv


class StraightRecoveryEnv(StabilityPriorityEnv):
    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        command = info['command']
        difference = jp.abs(self.PRM.commands-command)
        cell = jp.argmax(jp.all(difference == jp.min(difference, axis=0), axis=1))
        profile = self._profiles[cell, (info['imitation_i']+15)%40]
        swing = ~(info['current_reference_motion'][32:34] > .5)
        heights = sole_heights(data, self._sole_vertices, self._sole_geometry, self._sole_partitions, self._floor_geom_id)
        lift = jp.clip(jp.maximum(heights, 0.)/jp.maximum(.012*profile, .006), 0., 1.)
        score = jp.sum(swing*(~contact)*contact[::-1]*lift)/jp.maximum(jp.sum(swing), 1)
        quality = jp.where(jp.any(swing), score, jp.mean(contact))
        multiplier = jp.where(jp.linalg.norm(command) > .01, quality, 1.)
        mean = jp.sum(info['tracking_velocity_window'], axis=0)/jp.maximum(info['tracking_velocity_count'], 1)
        rewards['tracking_lin_vel'] = axis_tracking(command, mean, minimum_width=.01)*multiplier
        return rewards


@contextmanager
def stronger_rehearsal(bank):
    original = losses.compute_ppo_loss
    states, labels = bank
    def loss(params, normalizer_params, data, rng, ppo_network, **kwargs):
        total, metrics = original(params, normalizer_params, data, rng, ppo_network=ppo_network, **kwargs)
        indices = jax.random.randint(jax.random.fold_in(rng, 2009), (6, 32), 0, states.shape[1])
        observations, targets = states[jp.arange(6)[:, None], indices], labels[jp.arange(6)[:, None], indices]
        logits = ppo_network.policy_network.apply(normalizer_params, params.policy, {'state': observations})
        action = ppo_network.parametric_action_distribution.mode(logits)
        excess = jp.maximum(jp.abs(action-jax.lax.stop_gradient(targets))-.01, 0.)
        cost = .10*jp.mean(jp.square(excess/.10))
        return total+cost, dict(metrics, nominal_replay_loss=cost,
            nominal_replay_rms=jp.sqrt(jp.mean(jp.square(action-targets))))
    losses.compute_ppo_loss = loss
    try:
        yield
    finally:
        losses.compute_ppo_loss = original
