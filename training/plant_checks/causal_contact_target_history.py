"""Physics/reference hypotheses copied from reviewed native diagnostics.

No hardware access. Sources and extraction boundaries: origins.json.
"""

from contextlib import contextmanager
from unittest import mock
import mujoco
import numpy as np
from . import contact_target_history as original

class CausalContactTargetHistory(original.ContactTargetHistory):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cached_loads = None

    def step(self, model, data):
        if model._address != self.model_address:
            return self.original_step(model, data)
        self.steps += 1
        if not self.enabled:
            return self.original_step(model, data)
        if self.data_address is None:
            self.data_address = data._address
            self.state = data.ctrl.copy()
            self.cached_loads = original.normal_loads(model, data, self.feet, self.floor)
            self.initializations += 1
        elif data._address != self.data_address:
            raise ValueError('One continuous MjData per causal history context')
        received = data.ctrl.copy()
        if not np.isfinite(received).all(): raise FloatingPointError('Nonfinite received target')
        loads = self.cached_loads.copy()
        widths = self.widths(loads)
        effective = received.copy()
        effective[self.knees] = np.clip(self.state[self.knees], received[self.knees]-widths,
                                         received[self.knees]+widths)
        self.state = effective
        self.max_load = np.maximum(self.max_load, loads)
        self.max_width = np.maximum(self.max_width, widths)
        self.width_sum += widths; self.loaded_steps += loads > 0.
        self.max_target_gap = max(self.max_target_gap, float(np.max(np.abs(effective-received))))
        data.ctrl[:] = effective
        try:
            result = self.original_step(model, data)
            # Capture before any observer can recompute the current-state solve.
            self.cached_loads = original.normal_loads(model, data, self.feet, self.floor)
            return result
        finally:
            data.ctrl[:] = received

    def statistics(self):
        return dict(super().statistics(), dedicated_previous_step_load_cache=True,
            normal_load_source='End of previous mj_step; observational mj_forward calls cannot refresh this cache')

@contextmanager
def causal_contact_target_history(model, peak_widths, load_fraction=.25):
    if original._ACTIVE: raise RuntimeError('Native history contexts cannot be nested')
    history = CausalContactTargetHistory(model, peak_widths, load_fraction, mujoco.mj_step, mujoco.mj_forward)
    original._ACTIVE = True
    try:
        with mock.patch.object(mujoco, 'mj_step', history.step), mock.patch.object(mujoco, 'mj_forward', history.forward):
            yield history
    finally:
        original._ACTIVE = False

