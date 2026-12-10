"""Align training reference phases without shifting actor or sender clocks."""

import jax.numpy as jp

from motion_objective.environment import MotionObjectiveEnv


class ReferencePhaseView:
    def __init__(self, reference, offset):
        if not isinstance(offset, int) or not 0 <= offset < 40:
            raise ValueError("A fixed global offset in the40-tick reference is required")
        self.reference, self.offset = reference, offset
        for name in ("home", "commands", "frames", "period", "fps", "nb_steps_in_period", "source_sha256"):
            setattr(self, name, getattr(reference, name))

    def get_reference_motion(self, dx, dy, dtheta, index):
        active = jp.linalg.norm(jp.array([dx, dy, dtheta])) > .01
        shift = jp.where(active, self.offset, 0)
        return self.reference.get_reference_motion(dx, dy, dtheta, index+shift)


class PhaseAlignedEnv(MotionObjectiveEnv):
    def __init__(self, *args, reference_offset=15, **kwargs):
        if not isinstance(reference_offset, int) or not 0 <= reference_offset < 40:
            raise ValueError("Reference offset must be one fixed40-tick phase convention")
        self.reference_offset = reference_offset
        super().__init__(*args, **kwargs)
        if reference_offset:
            self.PRM = ReferencePhaseView(self.PRM, reference_offset)
