"""Explicit75/175,40-tick reference/roll transfer environment.

Keep the protected physical home and actor ABI. Use additive grounded resets,
sent-target history,post-sender target delay,and held-idle keyboard semantics.
This is an independent experiment,not a change to the frozen73/27 controls.
"""

from contextlib import chdir
import json
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env
import numpy as np

from command_tracking import tracking_scores, update_velocity_window
from heading_transfer.protocol import command_mode, cross_track, heading_features, sole_heights, target_queue_step
from portable_reference import CheckedReference40
from official_headless.body_stability import roll_costs
from official_headless.compat import geoms_colliding
from official_headless.environment import OfficialHeadless, config as official_config
from official_headless.episode_logging import KEEP
from official_headless.paths import UPSTREAM, activate
from offline_checks.native_components import sensor_rotation
from velocity_frames import heading_relative_twist

activate()
from playground.open_duck_mini_v2 import joystick
from playground.open_duck_mini_v2.custom_rewards import reward_imitation


def transfer_config(parent_manifest, evaluation=False):
    parent = json.loads(Path(parent_manifest).read_text())["env"]
    cfg = official_config()
    for name in ("lin_vel_x", "lin_vel_y", "ang_vel_yaw", "encoder_bias", "gyro_bias", "accelerometer_bias",
                 "imu_mount_radians", "heading_drift_rate", "reset_joint_noise", "reset_foot_clearance",
                 "command_minimum", "command_anchor_probability", "command_anchor_speeds", "command_rehearsal_probability",
                 "command_rehearsal_maximum"):
        cfg[name] = parent[name]
    cfg.push_config.magnitude_range = parent["push_config"]["magnitude_range"]
    cfg.push_config.interval_range = parent["push_config"]["interval_range"]
    cfg.reward_config.scales["roll_stability"] = -.5
    cfg.roll_allowance_radians = float(np.deg2rad(4.))
    cfg.roll_rate_fraction = .1
    cfg.roll_ramp_steps = 8000
    cfg.randomization_initial_fraction = .3
    cfg.randomization_ramp_steps = 12000
    cfg.idle_steps = 50
    cfg.move_steps = 650
    cfg.reset_velocity_noise = .05
    cfg.evaluation = evaluation
    if evaluation:
        cfg.noise_config.level = 0.
        cfg.reset_joint_noise = 0.
        cfg.reset_velocity_noise = 0.
        cfg.push_config.enable = False
    return cfg


class HeadingReferenceEnv(OfficialHeadless):
    def __init__(self, parent_checkpoint, reference_probe, cfg=None):
        parent = Path(parent_checkpoint).resolve().parent.parent
        self._parent_contract = json.loads((parent/"policy_contract.json").read_text())
        if (self._parent_contract["schema"] != "miniduck_mujoco_headless_75_heading"
                or self._parent_contract["phase_period_steps"] != 40):
            raise ValueError("Explicit protected75/40 parent required")
        self._retargeted_reference = CheckedReference40(reference_probe)
        with chdir(UPSTREAM):
            joystick.Joystick.__init__(self, task="official_headless",
                config=transfer_config(parent/"run_config.json") if cfg is None else cfg)

    def _post_init(self):
        super()._post_init()
        self._init_q = jp.asarray(self._parent_contract["initial_qpos_wxyz"])
        np.testing.assert_allclose(self._init_q[7:], self._default_actuator, atol=1e-7, rtol=0.)
        np.testing.assert_array_equal(self._retargeted_reference.home[7:].astype(np.float32),
            np.asarray(self._init_q[7:]))
        data = mujoco.MjData(self.mj_model)
        data.qpos[:] = np.asarray(self._init_q)
        mujoco.mj_forward(self.mj_model, data)
        self._home_gravity = jp.asarray(-data.site_xmat[self._site_id].reshape(3, 3)[2])
        ids, vertices, partitions, count = [], [], [], 0
        for geom in self._feet_geom_id:
            mesh = self.mj_model.geom_dataid[geom]
            start, size = self.mj_model.mesh_vertadr[mesh], self.mj_model.mesh_vertnum[mesh]
            vertices.append(self.mj_model.mesh_vert[start:start+size])
            ids.extend([geom]*size)
            partitions.append(np.arange(count, count+size))
            count += size
        self._sole_vertices = jp.asarray(np.concatenate(vertices))
        self._sole_geometry = np.asarray(ids)
        self._sole_partitions = partitions
        self._nominal_properties = {name: jp.asarray(getattr(self.mjx_model, name)) for name in
            ("geom_friction", "body_ipos", "dof_frictionloss", "dof_armature", "body_mass",
             "actuator_gainprm", "actuator_biasprm")}

    def _physical_model(self, info):
        age = info[KEEP]["transfer_steps"]
        fraction = self._config.randomization_initial_fraction+(1.-self._config.randomization_initial_fraction)*jp.clip(
            age/self._config.randomization_ramp_steps, 0., 1.)
        # qpos0 stays randomized throughout: changing its zero offset during an
        # episode would change geometry after a correctly grounded reset.
        return self.mjx_model.tree_replace({name: original+fraction*(getattr(self.mjx_model, name)-original)
            for name, original in self._nominal_properties.items()})

    def sample_command(self, rng):
        keys = jax.random.split(rng, 7)
        cfg = self._config
        ranges = jp.array([cfg.lin_vel_x, cfg.lin_vel_y, cfg.ang_vel_yaw])
        sign = jp.where(jax.random.bernoulli(keys[0], shape=(3,)), 1., -1.)
        maximum = jp.where(sign > 0, ranges[:, 1], -ranges[:, 0])
        rehearse = jax.random.bernoulli(keys[1], cfg.command_rehearsal_probability)
        maximum = jp.where(rehearse, jp.minimum(maximum, jp.array(cfg.command_rehearsal_maximum)), maximum)
        value = sign*jax.random.uniform(keys[2], (3,), minval=jp.array(cfg.command_minimum), maxval=maximum)
        anchor = jp.where(jax.random.bernoulli(keys[3]), jp.array(cfg.command_minimum), jp.array(cfg.command_anchor_speeds))
        value = jp.where(jax.random.bernoulli(keys[4], cfg.command_anchor_probability), sign*anchor, value)
        value *= jax.nn.one_hot(jax.random.randint(keys[5], (), 0, 3), 3)
        return jp.where(jax.random.bernoulli(keys[6], .1), jp.zeros(3), value)

    def _scheduled_command(self, info):
        tick = info["command_tick"]
        moving = (tick >= self._config.idle_steps) & (tick < self._config.idle_steps+self._config.move_steps)
        return jp.where(moving, info["pending_command"], jp.zeros(3))

    def reset(self, rng):
        cfg = self._config
        keys = jax.random.split(rng, 15)
        qpos = self._init_q.at[:2].add(jax.random.uniform(keys[1], (2,), minval=-.05, maxval=.05))
        yaw = jax.random.uniform(keys[2], (1,), minval=-3.14, maxval=3.14)
        rotation = math.axis_angle_to_quat(jp.array([0., 0., 1.]), yaw)
        qpos = qpos.at[3:7].set(math.quat_mul(rotation, self._init_q[3:7]))
        qpos = qpos.at[7:].add(jax.random.uniform(keys[3], (10,), minval=-cfg.reset_joint_noise, maxval=cfg.reset_joint_noise))
        qpos = qpos.at[7:].set(jp.clip(qpos[7:], self._lowers, self._uppers))
        qvel = jp.zeros(16).at[:6].set(jax.random.uniform(keys[4], (6,),
            minval=-cfg.reset_velocity_noise, maxval=cfg.reset_velocity_noise))
        noise = cfg.noise_config.level
        delay = lambda key: jp.where(noise > 0, jax.random.randint(key, (), 0, 3), 0)
        interval = jax.random.uniform(keys[5], (), minval=cfg.push_config.interval_range[0], maxval=cfg.push_config.interval_range[1])
        info = dict(rng=keys[0], step=jp.int32(0), command_tick=jp.int32(0), command=jp.zeros(3),
            pending_command=self.sample_command(keys[6]), last_act=jp.zeros(10), last_last_act=jp.zeros(10),
            last_last_last_act=jp.zeros(10), motor_targets=jp.asarray(self._default_actuator),
            target_queue=jp.tile(self._default_actuator, (3, 1)), action_delay=delay(keys[7]), imu_delay=delay(keys[8]),
            actor_imu_queue=jp.zeros((3, 6)), actor_imu_queue_initialized=jp.array(False),
            encoder_bias=noise*jax.random.uniform(keys[9], (10,), minval=-cfg.encoder_bias, maxval=cfg.encoder_bias),
            gyro_bias=noise*jax.random.uniform(keys[10], (3,), minval=-cfg.gyro_bias, maxval=cfg.gyro_bias),
            accelerometer_bias=noise*jax.random.uniform(keys[11], (3,), minval=-cfg.accelerometer_bias, maxval=cfg.accelerometer_bias),
            imu_mount=sensor_rotation(noise*jax.random.uniform(keys[12], (3,), minval=-cfg.imu_mount_radians, maxval=cfg.imu_mount_radians)),
            heading_drift=noise*jax.random.uniform(keys[13], (), minval=-cfg.heading_drift_rate, maxval=cfg.heading_drift_rate),
            control_active=jp.array(False), command_mode=jp.int32(0), command_heading=jp.asarray(yaw[0]),
            command_origin_xy=qpos[:2], command_age=jp.int32(0), feet_air_time=jp.zeros(2),
            last_contact=jp.zeros(2, dtype=bool), swing_peak=jp.zeros(2), push=jp.zeros(2), push_step=jp.int32(0),
            push_interval_steps=jp.round(interval/self.dt).astype(jp.int32), action_history=jp.zeros(30), imu_history=jp.zeros(9),
            imitation_i=jp.int32(0), imitation_phase=jp.array([1., 0.]),
            current_reference_motion=self.PRM.get_reference_motion(0., 0., 0., 0),
            tracking_velocity_window=jp.zeros((40, 3)), tracking_velocity_count=jp.int32(0), tracking_command=jp.zeros(3),
            applied_motor_target=jp.asarray(self._default_actuator))
        info[KEEP] = dict(transfer_steps=jp.int32(0))
        info["command"] = self._scheduled_command(info)
        model = self._physical_model(info)
        data = mjx.make_data(model).replace(qpos=qpos, qvel=qvel, ctrl=qpos[7:])
        data = mjx.kinematics(model, data)
        height = sole_heights(data, self._sole_vertices, self._sole_geometry, self._sole_partitions, self._floor_geom_id)
        data = data.replace(qpos=data.qpos.at[2].add(cfg.reset_foot_clearance-jp.min(height)))
        data = mjx.forward(model, data)
        contact = self._contacts(data)
        metrics = {("reward/" if scale > 0 else "cost/")+name: jp.zeros(())
            for name, scale in cfg.reward_config.scales.items() if scale}
        metrics.update(swing_peak=jp.zeros(()), roll_strength=jp.zeros(()), randomization_strength=jp.zeros(()))
        obs = self._get_obs(data, info, contact)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def _contacts(self, data):
        return jp.array([geoms_colliding(data, geom, self._floor_geom_id) for geom in self._feet_geom_id])

    def _get_obs(self, data, info, contact):
        info["command"] = self._scheduled_command(info)
        active = jp.max(jp.abs(info["command"])) > .01
        changed = active != info["control_active"]
        for name in ("last_act", "last_last_act", "last_last_last_act"):
            info[name] = jp.where(changed, jp.zeros(10), info[name])
        info["imitation_i"] = jp.where(changed, 0, info["imitation_i"])
        angle = info["imitation_i"]*2*jp.pi/40
        info["imitation_phase"] = jp.array([jp.cos(angle), jp.sin(angle)])
        info["control_active"] = active
        mode = command_mode(info["command"])
        yaw = jp.arctan2(data.site_xmat[self._site_id, 1, 0], data.site_xmat[self._site_id, 0, 0])
        switched = mode != info["command_mode"]
        info["command_heading"] = jp.where(switched, yaw, info["command_heading"])
        info["command_origin_xy"] = jp.where(switched, data.qpos[:2], info["command_origin_xy"])
        info["command_age"] = jp.where(switched, 0, info["command_age"])
        info["command_mode"] = mode
        speed_changed = jp.any(info["tracking_command"] != info["command"])
        info["tracking_velocity_window"] = jp.where(speed_changed, 0., info["tracking_velocity_window"])
        info["tracking_velocity_count"] = jp.where(speed_changed, 0, info["tracking_velocity_count"])
        info["tracking_command"] = info["command"]
        info["current_reference_motion"] = self.PRM.get_reference_motion(*info["command"], info["imitation_i"])
        obs = super()._get_obs(data, info, contact)
        raw = obs["state"][:6]
        mounted = jp.concatenate([info["imu_mount"]@raw[:3]+info["gyro_bias"],
            info["imu_mount"]@raw[3:6]+info["accelerometer_bias"]])
        queue = jp.roll(info["actor_imu_queue"], 1, axis=0).at[0].set(mounted)
        queue = jp.where(info["actor_imu_queue_initialized"], queue, jp.tile(mounted, (3, 1)))
        info["actor_imu_queue"], info["actor_imu_queue_initialized"] = queue, jp.array(True)
        state = obs["state"].at[:6].set(queue[info["imu_delay"]]).at[9:19].add(info["encoder_bias"])
        drift = jp.clip(info["heading_drift"]*info["command_age"]*self.dt, -.1, .1)
        features = heading_features(info["command"], yaw+drift, info["command_heading"])
        cross = cross_track(info["command"], data.qpos[:2], info["command_origin_xy"], info["command_heading"])
        obs["state"] = jp.concatenate([state, features])
        obs["privileged_state"] = jp.concatenate([state, features, obs["privileged_state"][73:], cross[None]])
        return obs

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        rewards = super()._get_reward(data, action, info, metrics, done, first_contact, contact)
        base = self.get_floating_base_qpos(data.qpos)
        twist = heading_relative_twist(base[3:7], self.get_floating_base_qvel(data.qvel))
        history, count, mean = update_velocity_window(info["tracking_velocity_window"], info["tracking_velocity_count"], twist)
        info["tracking_velocity_window"], info["tracking_velocity_count"] = history, count
        linear, yaw = tracking_scores(info["command"], mean, self._config.reward_config.tracking_sigma)
        rewards.update(tracking_lin_vel=linear, tracking_ang_vel=yaw,
            imitation=reward_imitation(base, twist, self.get_actuator_joints_qpos(data.qpos),
                self.get_actuator_joints_qvel(data.qvel), contact, info["current_reference_motion"], info["command"], True))
        gravity = -data.site_xmat[self._site_id, 2]
        angle, rate, _, _ = roll_costs(self.get_gyro(data), gravity, self._home_gravity, self._config.roll_allowance_radians)
        strength = jp.clip(info[KEEP]["transfer_steps"]/self._config.roll_ramp_steps, 0., 1.)
        rewards["roll_stability"] = strength*(angle+self._config.roll_rate_fraction*rate)
        return rewards

    def step(self, state, action):
        info = state.info
        active = jp.max(jp.abs(info["command"])) > .01
        action = jp.where(active, jp.clip(action, -1., 1.), jp.zeros(10))
        info["imitation_i"] = jp.where(active, (info["imitation_i"]+1)%40, 0)
        angle = info["imitation_i"]*2*jp.pi/40
        info["imitation_phase"] = jp.array([jp.cos(angle), jp.sin(angle)])
        info["current_reference_motion"] = self.PRM.get_reference_motion(*info["command"], info["imitation_i"])
        info["rng"], direction_key, magnitude_key = jax.random.split(info["rng"], 3)
        theta = jax.random.uniform(direction_key, (), maxval=2*jp.pi)
        magnitude = jax.random.uniform(magnitude_key, (), minval=self._config.push_config.magnitude_range[0],
            maxval=self._config.push_config.magnitude_range[1])
        age = info[KEEP]["transfer_steps"]
        push_strength = jp.clip(age/self._config.randomization_ramp_steps, 0., 1.)
        triggered = ((info["push_step"]+1)%info["push_interval_steps"] == 0)*self._config.push_config.enable
        push = jp.array([jp.cos(theta), jp.sin(theta)])*magnitude*triggered*push_strength
        qvel = state.data.qvel.at[:2].add(push)
        sent, applied, queue = target_queue_step(action, info["motor_targets"], info["target_queue"],
            info["action_delay"], jp.asarray(self._default_actuator), jp.stack([self._lowers, self._uppers], axis=-1))
        info["motor_targets"], info["target_queue"], info["applied_motor_target"] = sent, queue, applied
        model = self._physical_model(info)
        data = mjx_env.step(model, state.data.replace(qvel=qvel), applied, self.n_substeps)
        contact = self._contacts(data)
        first_contact = (info["feet_air_time"] > 0.)*(contact | info["last_contact"])
        info["feet_air_time"] += self.dt
        info["swing_peak"] = jp.maximum(info["swing_peak"], data.site_xpos[self._feet_site_id, -1])
        done = self._get_termination(data)
        rewards = self._get_reward(data, action, info, state.metrics, done, first_contact, contact)
        weighted = {name: value*self._config.reward_config.scales[name] for name, value in rewards.items()}
        reward = jp.clip(sum(weighted.values())*self.dt, 0., 10000.)
        metrics = dict(state.metrics)
        for name, value in weighted.items():
            scale = self._config.reward_config.scales[name]
            if scale:
                metrics[("reward/" if scale > 0 else "cost/")+name] = value if scale > 0 else -value
        metrics.update(swing_peak=jp.mean(info["swing_peak"]),
            roll_strength=jp.clip(age/self._config.roll_ramp_steps, 0., 1.),
            randomization_strength=self._config.randomization_initial_fraction+(1.-self._config.randomization_initial_fraction)*push_strength)
        info["last_last_last_act"], info["last_last_act"], info["last_act"] = info["last_last_act"], info["last_act"], action
        info["last_contact"] = contact
        info["feet_air_time"] *= ~contact
        info["swing_peak"] *= ~contact
        info["push"], info["push_step"] = push, info["push_step"]+1
        info["step"], info["command_tick"], info["command_age"] = info["step"]+1, info["command_tick"]+1, info["command_age"]+1
        info[KEEP] = dict(info[KEEP], transfer_steps=age+1)
        obs = self._get_obs(data, info, contact)
        return state.replace(data=data, obs=obs, reward=reward, done=done.astype(reward.dtype), metrics=metrics, info=info)
