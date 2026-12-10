"""Strict hardware-free73 adapter. Never accepts the existing75 contract."""

import hashlib
import json
from pathlib import Path

import numpy as np

from official_headless.protocol import LAYOUT, Protocol


def vector(value, size, name):
    value = np.asarray(value, np.float32)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite values for {name}")
    return value


class Policy73(Protocol):
    def __init__(self, contract):
        self.contract = contract
        if (contract.get("schema") != "official_headless_73"
                or contract.get("observation_layout") != LAYOUT
                or contract.get("initial_phase_features") != [0., 0.]
                or contract.get("phase_order") != ["cos", "sin"]
                or contract.get("heading_feedback") is not False):
            raise ValueError("Unsupported original-style73 contract")
        for key, expected in dict(dt=.02, action_clip=1., action_scale=.25,
                max_motor_velocity=5.24, dof_vel_scale=.05, phase_period_steps=27).items():
            if not np.isclose(contract.get(key, np.nan), expected):
                raise ValueError("Unsupported setting: " + key)
        self.default = vector(contract["default_joint_positions"], 10, "home")
        limits = np.asarray(contract["joint_limits"], np.float32)
        if (limits.shape != (10, 2) or not np.isfinite(limits).all()
                or np.any(limits[:, 0] >= limits[:, 1])
                or np.any(self.default < limits[:, 0]) or np.any(self.default > limits[:, 1])):
            raise ValueError("Invalid joint ranges/home")
        self.session = None
        super().__init__(self.default, limits)

    def reset(self):
        super().reset()
        self.heading = 0.
        self.last_heading_time = self.last_yaw_rate = None

    def update_heading(self, gyro, gravity, timestamp):
        gyro, gravity = vector(gyro, 3, "gyro"), vector(gravity, 3, "gravity")
        norm = float(np.linalg.norm(gravity))
        if not np.isfinite(timestamp) or not 7. < norm < 12.:
            raise ValueError("Invalid IMU timestamp/gravity")
        projected = -gravity / norm
        denom = float(projected[1] ** 2 + projected[2] ** 2)
        if denom < .25:
            raise ValueError("Unsafe attitude for relative heading reconstruction")
        yaw_rate = float(-(projected[1] * gyro[1] + projected[2] * gyro[2]) / denom)
        if self.last_heading_time is not None:
            dt = timestamp - self.last_heading_time
            if not 0 <= dt <= .10:
                raise ValueError("Invalid/stale IMU heading interval")
            self.heading += .5 * (yaw_rate + self.last_yaw_rate) * dt
        self.last_heading_time, self.last_yaw_rate = timestamp, yaw_rate
        return self.heading

    def build(self, gyro, accel, command, q, dq, contacts, heading=None):
        contacts = vector(contacts, 2, "contacts")
        if not np.isin(contacts, [0., 1.]).all():
            raise ValueError("Contacts must be boolean left/right")
        if heading is not None and not np.isfinite(heading):
            raise ValueError("Invalid diagnostic heading")
        # Heading is measured for evaluation/protection, never fed to this actor.
        return super().build(vector(gyro, 3, "gyro"), vector(accel, 3, "accel"),
            vector(command, 3, "command"), vector(q, 10, "q"), vector(dq, 10, "dq"), contacts)

    def target(self, action):
        action = vector(action, 10, "action")
        if np.max(np.abs(action)) > 1.00001:
            raise ValueError("Unbounded action")
        return super().target(action)

    def commit(self, action, target):
        super().commit(vector(action, 10, "action"), vector(target, 10, "target"))

    @classmethod
    def load(cls, path):
        import onnxruntime as ort
        path = Path(path)
        contract = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != contract.get("onnx_sha256"):
            raise ValueError("ONNX hash mismatch")
        policy = cls(contract)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        policy.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        inputs, outputs = policy.session.get_inputs(), policy.session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].shape != [1, 73]
                or outputs[0].shape != [1, 10] or inputs[0].type != "tensor(float)"
                or outputs[0].type != "tensor(float)"):
            raise ValueError("ONNX dimensions/type differ from73 contract")
        return policy

    def infer(self, obs):
        if self.session is None:
            raise ValueError("No ONNX loaded")
        obs = vector(obs, 73, "observation")
        action = vector(self.session.run(None,
            {self.session.get_inputs()[0].name: obs[None]})[0][0], 10, "actor output")
        if np.max(np.abs(action)) > 1.00001:
            raise ValueError("Actor violated bounded output contract")
        return np.clip(action, -1., 1.)

    def warmup(self, steps=20):
        self.reset()
        try:
            for _ in range(steps):
                obs = self.build(np.zeros(3), [0., 0., 9.81], np.zeros(3),
                    self.default, np.zeros(10), np.ones(2))
                action = self.infer(obs)
                self.commit(action, self.target(action))
        finally:
            self.reset()
