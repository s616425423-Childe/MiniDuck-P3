"""Age-aware full reset,retaining upstream step/timeout/random-key semantics."""

from brax.envs.wrappers import training as brax_training
import jax
import jax.numpy as jp
from mujoco_playground import wrapper

from official_headless.episode_logging import CaptureTerminalTransition, RestoreEpisodeLogging, KEEP
from preflight import wrap as original_wrap


class AgeVmap(brax_training.VmapWrapper):
    def reset_at_age(self, rng, age):
        return jax.vmap(self.env.reset_at_age)(rng, age)


class AgeRandomizedVmap(wrapper.BraxDomainRandomizationVmapWrapper):
    def reset_at_age(self, rng, age):
        def reset(model, key, counter):
            with self.v_env_fn(model) as env:
                return env.reset_at_age(key, counter)
        return jax.vmap(reset, in_axes=(self._in_axes, 0, 0))(self._mjx_model_v, rng, age)


class AgeEpisode(brax_training.EpisodeWrapper):
    def reset_at_age(self, rng, age):
        state = self.env.reset_at_age(rng, age)
        # These are the pinned EpisodeWrapper.reset bookkeeping fields. Its
        # step function is inherited unchanged and checked by exact controls.
        for name in ("steps", "truncation", "episode_done"):
            state.info[name] = jp.zeros(rng.shape[:-1])
        state.info["episode_metrics"] = {name: jp.zeros(rng.shape[:-1])
            for name in ("sum_reward", "length", *state.metrics.keys())}
        return state


class AgeCapture(CaptureTerminalTransition):
    def reset_at_age(self, rng, age):
        return self.capture(self.env.reset_at_age(rng, age))


class AgeAutoReset(wrapper.BraxAutoResetWrapper):
    def __init__(self, env):
        super().__init__(env, full_reset=True)
        self._next_reset_ages = None

    def reset(self, rng):
        if self._next_reset_ages is None:
            return super().reset(rng)
        keys = jax.vmap(jax.random.split)(rng)
        rng, key = keys[..., 0], keys[..., 1]
        state = self.env.reset_at_age(key, self._next_reset_ages)
        state.info[f"{self._info_key}_first_data"] = state.data
        state.info[f"{self._info_key}_first_obs"] = state.obs
        state.info[f"{self._info_key}_rng"] = rng
        state.info[f"{self._info_key}_done_count"] = jp.zeros(key.shape[:-1], dtype=int)
        return state

    def step(self, state, action):
        if self._next_reset_ages is not None:
            raise RuntimeError("Auto-reset tracing context is not reentrant")
        # Contract action_repeat is1 and the underlying environment increments
        # transfer_steps once. Upstream prepares reset before that transition.
        self._next_reset_ages = state.info[KEEP]["transfer_steps"]+1
        try:
            return super().step(state, action)
        finally:
            self._next_reset_ages = None


def wrap_consistent(env, *, episode_length, action_repeat, randomization_fn=None, enabled=True):
    if not enabled:
        return original_wrap(env, episode_length=episode_length, action_repeat=action_repeat,
            randomization_fn=randomization_fn)
    if action_repeat != 1 or not hasattr(env, "reset_at_age"):
        raise ValueError("Age-aware75/40 environment and action_repeat1 required")
    batched = AgeVmap(env) if randomization_fn is None else AgeRandomizedVmap(env, randomization_fn)
    episode = AgeEpisode(batched, episode_length, action_repeat)
    return RestoreEpisodeLogging(AgeAutoReset(AgeCapture(episode)))
