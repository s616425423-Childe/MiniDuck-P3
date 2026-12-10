"""Feed the preserved age into physical reset before forward/observations."""

from heading_transfer.environment import HeadingReferenceEnv
from official_headless.episode_logging import KEEP


class ResetConsistentEnv(HeadingReferenceEnv):
    def __init__(self, *args, **kwargs):
        self._reset_age = None
        super().__init__(*args, **kwargs)

    def reset_at_age(self, rng, age):
        if self._reset_age is not None:
            raise RuntimeError("Reset tracing context is not reentrant")
        if self._config.randomization_initial_fraction == 1.:
            # With constant physics,the original forward/observer trace is
            # sufficient. Only bookkeeping needs the preserved age.
            state = super().reset(rng)
            state.info[KEEP] = dict(state.info[KEEP], transfer_steps=age)
            return state
        self._reset_age = age
        try:
            return super().reset(rng)
        finally:
            self._reset_age = None

    def _physical_model(self, info):
        # Same trace-local context pattern as MJX's model-vmap wrapper. This
        # injection occurs before reset forward and the first sensor frame.
        if self._reset_age is not None:
            info[KEEP] = dict(info[KEEP], transfer_steps=self._reset_age)
        return super()._physical_model(info)
