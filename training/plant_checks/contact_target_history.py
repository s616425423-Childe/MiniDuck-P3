"""Physics/reference hypotheses copied from reviewed native diagnostics.

No hardware access. Sources and extraction boundaries: origins.json.
"""

import mujoco
import numpy as np

JOINTS = [side + "_" + name for side in ("left", "right")
    for name in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]

_ACTIVE = False

def normal_loads(model, data, feet, floor):
    loads = np.zeros(2)
    for contact_index in range(data.ncon):
        pair = tuple(int(v) for v in data.contact[contact_index].geom)
        if floor not in pair: continue
        other = pair[1] if pair[0] == floor else pair[0]
        if other not in feet: continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, contact_index, force)
        loads[feet.index(other)] += max(float(force[0]), 0.)
    if not np.isfinite(loads).all(): raise FloatingPointError('Nonfinite model contact load')
    return loads

class ContactTargetHistory:
    def __init__(self, model, peak_widths, load_fraction, original_step, original_forward):
        widths = np.asarray(peak_widths, dtype=float)
        if widths.shape == (): widths = np.repeat(widths, 2)
        if (widths.shape != (2,) or not np.isfinite(widths).all()
                or np.any(widths < 0.) or np.any(widths > .015)
                or load_fraction not in (.25, .5)):
            raise ValueError('Use two knee half-widths in [0,.015] and load fraction .25 or .5')
        if [model.actuator(i).name for i in range(model.nu)] != JOINTS:
            raise ValueError('Expected the unchanged ten-joint actuation contract')
        self.model_address = model._address
        self.data_address = None
        self.feet = [model.geom(side + '_foot_bottom_tpu').id for side in ('left', 'right')]
        self.floor = model.geom('floor').id
        self.knees = [model.actuator(side + '_knee').id for side in ('left', 'right')]
        self.weight = float(model.body_mass.sum() * np.linalg.norm(model.opt.gravity))
        if self.weight <= 0. or not np.isfinite(self.weight): raise ValueError('Positive model weight required')
        self.peak_widths = widths.copy(); self.load_fraction = load_fraction
        self.original_step, self.original_forward = original_step, original_forward
        self.enabled = bool(np.any(widths))
        self.state = None
        self.steps = self.initializations = 0
        self.max_load = np.zeros(2); self.max_width = np.zeros(2)
        self.width_sum = np.zeros(2); self.loaded_steps = np.zeros(2, dtype=int)
        self.max_target_gap = 0.

    def widths(self, loads):
        return self.peak_widths * np.clip(np.asarray(loads)/(self.load_fraction*self.weight), 0., 1.)

    def forward(self, model, data):
        if (not self.enabled or model._address != self.model_address or self.state is None
                or data._address != self.data_address):
            return self.original_forward(model, data)
        received = data.ctrl.copy()
        data.ctrl[:] = self.state
        try:
            return self.original_forward(model, data)
        finally:
            data.ctrl[:] = received

    def step(self, model, data):
        if model._address != self.model_address:
            return self.original_step(model, data)
        self.steps += 1
        if not self.enabled:
            return self.original_step(model, data)
        if self.data_address is None:
            self.data_address = data._address
            self.state = data.ctrl.copy()
            self.initializations += 1
        elif data._address != self.data_address:
            raise ValueError('One continuous MjData per history context; do not reset at a phase boundary')
        received = data.ctrl.copy()
        if not np.isfinite(received).all(): raise FloatingPointError('Nonfinite received target')
        # Read only the last completed solve, before applying this step's new target.
        loads = normal_loads(model, data, self.feet, self.floor)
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
            return self.original_step(model, data)
        finally:
            # Actor target history and the input recorder retain actual sent targets.
            data.ctrl[:] = received

    def statistics(self):
        return dict(physics_steps=self.steps, history_initializations=self.initializations,
            peak_half_widths_rad=self.peak_widths.tolist(), load_normalization_fraction=self.load_fraction,
            weight_n=self.weight, max_normal_load_n=self.max_load.tolist(),
            max_applied_half_width_rad=self.max_width.tolist(),
            mean_applied_half_width_rad=(self.width_sum/max(self.steps, 1)).tolist(),
            loaded_physics_steps=self.loaded_steps.tolist(), max_internal_target_gap_rad=self.max_target_gap,
            received_ctrl_restored_after_calls=True,
            normal_load_source='Last completed constraint solve; never force from the new target being applied',
            physical_parameters_identified=False)

