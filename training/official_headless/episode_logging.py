"""Preserve terminal metadata across upstream full-reset info replacement.

Data, observations, reward, done and random keys retain the upstream behavior.
The logging-only adapter remains available for explicit legacy PPO controls.
"""

from mujoco_playground import wrapper


KEEP = "AutoResetWrapper_preserve_info"
LOG = "terminal_episode_logging"


class CaptureEpisodeLogging(wrapper.Wrapper):
    fields = ("episode_done", "episode_metrics")

    @classmethod
    def capture(cls, state):
        info = dict(state.info)
        preserved = dict(info.get(KEEP, {}))
        preserved[LOG] = {key: info[key] for key in cls.fields}
        info[KEEP] = preserved
        return state.replace(info=info)

    def reset(self, rng):
        return self.capture(self.env.reset(rng))

    def step(self, state, action):
        return self.capture(self.env.step(state, action))


class CaptureTerminalTransition(CaptureEpisodeLogging):
    fields = ("truncation", "episode_done", "episode_metrics")


class RestoreEpisodeLogging(wrapper.Wrapper):
    def step(self, state, action):
        state = self.env.step(state, action)
        info = dict(state.info)
        info.update(info[KEEP][LOG])
        return state.replace(info=info)


def preserve_episode_logging(env):
    if not isinstance(env, wrapper.BraxAutoResetWrapper):
        raise ValueError("Expected the upstream full-reset wrapper")
    env.env = CaptureEpisodeLogging(env.env)
    return RestoreEpisodeLogging(env)


def preserve_terminal_transition(env):
    if not isinstance(env, wrapper.BraxAutoResetWrapper) or not env._full_reset:
        raise ValueError("Expected the upstream full-reset wrapper")
    env.env = CaptureTerminalTransition(env.env)
    return RestoreEpisodeLogging(env)
