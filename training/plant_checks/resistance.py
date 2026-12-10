"""Physics/reference hypotheses copied from reviewed native diagnostics.

No hardware access. Sources and extraction boundaries: origins.json.
"""

from contextlib import contextmanager
import mujoco
import numpy as np

def resistance(position, strength):
    return -float(strength) * float(np.clip(20. * (position - 1.5 - .015), 0., .7))

@contextmanager
def left_knee_resistance(model, strength=1.):
    if not np.isfinite(strength) or not 0. <= strength <= 1.:
        raise ValueError('Resistance strength must stay in [0,1]')
    previous = mujoco.get_mjcb_passive()
    if previous is not None:
        raise RuntimeError('Do not replace another installed passive callback')
    if strength == 0.:
        yield
        return
    qaddr = int(model.joint('left_knee').qposadr[0])
    dof = int(model.joint('left_knee').dofadr[0])
    address = model._address

    def callback(current_model, data):
        # MuJoCo callbacks are global. Only the explicitly registered model is affected.
        if current_model._address == address:
            data.qfrc_passive[dof] += resistance(data.qpos[qaddr], strength)

    mujoco.set_mjcb_passive(callback)
    try:
        yield
    finally:
        mujoco.set_mjcb_passive(previous)

class ResistanceStep:
    def __init__(self, original_step, specification, home=1.5, enabled=True):
        if specification["play_rad"] != 0 or specification["stiffness"] <= 0:
            raise ValueError("Expected the checked passive-resistance-only hypothesis")
        self.original_step = original_step
        self.specification, self.home, self.enabled = specification, home, enabled
        self.bound = specification["stiffness"] * max(.05 - specification["threshold_rad"], 0.)
        self.count = self.outside = self.capped = 0
        self.peak = 0.
        self.positions = []

    def force(self, position):
        raw = -self.specification["stiffness"] * max(
            position - self.home - self.specification["threshold_rad"], 0.)
        return max(raw, -self.bound) if self.enabled else 0.

    def __call__(self, model, data):
        index = model.actuator("left_knee").id
        joint = model.actuator_trnid[index, 0]
        address, dof = model.jnt_qposadr[joint], model.jnt_dofadr[joint]
        position = float(data.qpos[address])
        applied = self.force(position)
        data.qfrc_applied[dof] = applied
        self.count += 1
        self.outside += int(abs(position - self.home) > .05)
        self.capped += int(self.enabled and position > self.home + .05)
        self.peak = max(self.peak, abs(applied))
        self.positions.append(position)
        self.original_step(model, data)

    def statistics(self):
        return dict(physics_steps=self.count, added_resistance_enabled=self.enabled,
                    max_added_resistance_nm=self.peak, resistance_cap_nm=self.bound,
                    left_knee_range_rad=[min(self.positions), max(self.positions)],
                    outside_bench_angle_interval_fraction=self.outside / max(self.count, 1),
                    saturated_extrapolation_fraction=self.capped / max(self.count, 1))

