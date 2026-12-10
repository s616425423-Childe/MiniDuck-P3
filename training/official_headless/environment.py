"""Original seven-reward task with explicit model, reference and DOF adaptation."""

from contextlib import chdir
from pathlib import Path

import jax.numpy as jp

from .paths import ROOT, UPSTREAM, activate
from .reference import Reference

activate()
from playground.open_duck_mini_v2 import joystick


def config():
    return joystick.default_config()


class OfficialHeadless(joystick.Joystick):
    def __init__(self, cfg=None, reference=ROOT/'reference/motion.npz', diagnostic_reference=False):
        self._retargeted_reference = Reference(reference,diagnostic=diagnostic_reference)
        with chdir(UPSTREAM):
            super().__init__(task='official_headless',config=config() if cfg is None else cfg)

    def _post_init(self):
        super()._post_init()
        self.PRM = self._retargeted_reference
        # The collision-sole grounding correction is from FK, not a guessed
        # pitch offset. All joint targets and the inclined quaternion stay fixed.
        self._init_q = jp.asarray(self.PRM.home)

    def sample_command(self, rng):
        return super().sample_command(rng)[:3]
