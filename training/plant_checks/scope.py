"""Explicit model overlays using the unchanged native response mathematics."""

from contextlib import ExitStack, contextmanager
from unittest import mock

import mujoco
import numpy as np

from offline_checks import deployment_clock as kernel
from offline_checks.native_components import scenario, sole_heights, sole_vertices
from .causal_contact_target_history import causal_contact_target_history
from .models import apply_training_plant, apply_actuation
from .resistance import left_knee_resistance, ResistanceStep


@contextmanager
def plant_scope(values=None, *, clearance=.0005, resistance_strength=0., peaks=(0., 0.)):
    if clearance not in (.0005, .0015):
        raise ValueError("Only the declared73/75 reset clearances are supported")
    original = kernel.apply_plant
    record = {}
    with ExitStack() as stack:
        def prepare(model, settings):
            if record or settings != scenario("nominal", 1701):
                raise ValueError("One model per paired case with no additional randomization")
            original(model, settings)
            if values is not None:
                apply_training_plant(model, values, clearance)
                if resistance_strength:
                    apply_actuation(model, 1.5, 1.)
                data = mujoco.MjData(model)
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                lowest = float(np.min(sole_heights(data, sole_vertices(model))))
                if abs(lowest-clearance) > 1e-10:
                    raise ValueError("Declared plant reset clearance differs from FK")
                record["reset_lowest_sole_height_m"] = lowest
            stack.enter_context(left_knee_resistance(model, resistance_strength))
            record["history"] = stack.enter_context(causal_contact_target_history(model, peaks, .25))
        with mock.patch.object(kernel, "apply_plant", prepare):
            yield record


@contextmanager
def bench_resistance_scope(specification, enabled):
    if any(specification.get(key) != 1 for key in ("kp_scale", "damping_scale", "friction_scale")):
        raise ValueError("Bench-local resistance cannot silently modify linear actuator coefficients")
    step = ResistanceStep(mujoco.mj_step, specification, enabled=enabled)
    with mock.patch.object(mujoco, "mj_step", step):
        yield step
