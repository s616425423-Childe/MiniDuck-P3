"""ROSE5720 V22 backward: guarded continuation of proven V18 gait; sparse targeted corrections.
Training-only experimental optimization: improve left/right and step-to-step
swing distance and peak clearance while preserving six-direction motion.
The native policy action interface, original physical constraints and course evaluator are unchanged.
Not validated on user GPU or approved for hardware use.
"""
import jax
import jax.numpy as jp
import numpy as np
import mujoco

from classroom_paths import DATA
from stability_priority.environment import configuration
from stability_recovery import StraightRecoveryEnv
from heading_transfer.protocol import sole_heights
from motion_objective.terms import axis_tracking
from command_tracking import tracking_scores

def curriculum_config(evaluation=False):
    cfg = configuration(DATA / 'parent/checkpoints/parent', evaluation=evaluation)
    # V21 reuses the V18 working gait and stable reward scales; no new state fields.
    cfg.randomization_initial_fraction = .14
    cfg.randomization_ramp_steps = 170000
    cfg.roll_ramp_steps = 100000
    cfg.reset_velocity_noise = .025
    scales = cfg.reward_config.scales
    scales.alive = 3.5
    scales.imitation = 12.5
    scales.tracking_lin_vel = 14.5
    scales.tracking_ang_vel = 12.0
    scales.roll_stability = -1.38
    scales.action_rate = -1.95
    scales.stand_still = -2.8
    return cfg


class ClassroomEnv(StraightRecoveryEnv):
    def __init__(self, evaluation=False):
        super().__init__(DATA / 'parent/checkpoints/parent', DATA / 'reference',
                         curriculum_config(evaluation))
        home = mujoco.MjData(self.mj_model)
        home.qpos[:] = np.asarray(self._init_q)
        mujoco.mj_forward(self.mj_model, home)
        matrices = np.asarray(home.geom_xmat)[np.asarray(self._feet_geom_id)].reshape(2, 3, 3)
        self._home_sole_normals = jp.asarray(matrices[:, :, 2].copy())
        self._sole_geom_ids = jp.asarray(np.asarray(self._feet_geom_id), dtype=jp.int32)

    def reset(self, rng):
        state = super().reset(rng)
        state.info['v13_lift_ema'] = jp.zeros((2,), dtype=jp.float32)
        return self._v17_init(state)

    def reset_at_age(self, rng, age):
        state = super().reset_at_age(rng, age)
        state.info['v13_lift_ema'] = jp.zeros((2,), dtype=jp.float32)
        return self._v17_init(state)


    @staticmethod
    def _v17_init(state):
        # Identical static PyTree layout for initial and time-based auto-resets.
        zero = jp.zeros((2,), dtype=jp.float32)
        state.info['v17_prev_airborne'] = jp.zeros((2,), dtype=jp.bool_)
        state.info['v17_swing_min'] = zero
        state.info['v17_swing_max'] = zero
        state.info['v17_swing_peak'] = zero
        state.info['v17_swing_frames'] = zero
        state.info['v17_stride_ema'] = zero
        state.info['v17_stride_seen'] = zero
        state.info['v17_height_ema'] = zero
        state.info['v17_height_seen'] = zero
        state.info['v17_command_mode'] = jp.asarray(-9, dtype=jp.int32)
        # V18 command-relative body origin; initialized on BOTH reset paths.
        state.info['v18_anchor_xy'] = jp.zeros((2,), dtype=jp.float32)
        return state

    def sample_command(self, rng):
        if self._config.evaluation:
            return super().sample_command(rng)
        direction_key, tier_key, factor_key, idle_key = jax.random.split(rng, 4)
        # 56% of moving commands train stride regularity on forward/backward;
        # 44% preserve lateral and yaw gaits. No loss of command directions.
        direction = jax.random.choice(direction_key, jp.arange(6),
                    p=jp.asarray([.08,.68,.06,.06,.06,.06]))
        low = jp.asarray([.04,.04,.06,.06,.25,.25])
        high = jp.asarray([.07,.07,.09,.09,.40,.40])
        magnitude = jp.where(jax.random.bernoulli(tier_key, .70),
                             low[direction], high[direction])
        magnitude *= jax.random.uniform(factor_key,(),minval=.92,maxval=1.08)
        basis = jp.asarray([[1.,0.,0.],[-1.,0.,0.],
                            [0.,1.,0.],[0.,-1.,0.],
                            [0.,0.,1.],[0.,0.,-1.]])
        return jp.where(jax.random.bernoulli(idle_key, .06),
                        jp.zeros(3), basis[direction]*magnitude)

    def _get_reward(self, data, action, info, metrics, done, first_contact, contact):
        r = super()._get_reward(data, action, info, metrics, done,
                                first_contact, contact)
        cmd = info['command']
        forward = cmd[0] > .01
        backward = cmd[0] < -.01
        straight = jp.abs(cmd[0]) > .01
        lateral = jp.abs(cmd[1]) > .01
        translation = straight | lateral
        turning = jp.abs(cmd[2]) > .01
        active = translation | turning
        nonforward = backward | lateral | turning

        # A common bilateral 40-tick contact reference for ALL directions.
        # It reuses the established forward-capable phase rather than forcing
        # direction-specific reference actions or altering the 75->10 ABI.
        expected_stance = info['current_reference_motion'][32:34] > .5
        expected_swing = ~expected_stance
        mask = expected_swing.astype(jp.float32)
        clearance = sole_heights(data, self._sole_vertices, self._sole_geometry,
                                 self._sole_partitions, self._floor_geom_id)
        # Smooth feedback from the first millimetres of lift, with a
        # physically grounded extra reward for truly airborne swing feet.
        target = jp.where(backward, .013,
                 jp.where(lateral, .012,
                 jp.where(turning, .013, .011)))
        fraction = jp.clip(jp.maximum(clearance, 0.)/target, 0., 1.)
        partial = jp.sqrt(fraction + 1.e-6) - .001
        airborne = (~contact).astype(jp.float32)
        other_on_ground = contact[::-1].astype(jp.float32)
        lift = (.48*partial + .52*fraction*airborne) * (.15 + .85*other_on_ground)
        phase_quality = jp.sum(mask*lift)/jp.maximum(jp.sum(mask), 1.)
        correct_one_leg_support = jp.sum(mask*airborne*other_on_ground)/jp.maximum(
                                  jp.sum(mask), 1.)
        contact_match = jp.mean((contact == expected_stance).astype(jp.float32))

        # Use the SAME two-element state already present in V14, preventing
        # JAX PyTree key mismatches across auto-reset branches.
        previous = info['v13_lift_ema']
        updated = jp.where(expected_swing & active,
                           .92*previous + .08*lift, previous)
        info['v13_lift_ema'] = updated
        # Geometric mean gives a strong bilateral objective without making
        # any individual leg's reward vanish when the other initially fails.
        bilateral = jp.sqrt(jp.maximum(updated[0]*updated[1], 0.) + 1.e-6) - .001
        imbalance = jp.abs(updated[0]-updated[1])
        neither_foot_lift = jp.any(expected_swing) & jp.all(contact)
        both_airborne = jp.all(~contact)
        misses = jp.sum(mask*(1.-lift))/jp.maximum(jp.sum(mask),1.)
        wrong_foot_airborne = jp.mean(expected_stance.astype(jp.float32)*airborne)
        # Extra lift incentive when the command is not forward; maintain the
        # learned forward gait through 24% rehearsal commands.
        gait_bonus = jp.where(nonforward, 1.23, .87)
        r['imitation'] = jp.where(active, gait_bonus*(
            1.15*phase_quality + .73*correct_one_leg_support +
            1.35*bilateral + .17*contact_match), 0.)

        mean = jp.sum(info['tracking_velocity_window'], axis=0)/jp.maximum(
               info['tracking_velocity_count'], 1)
        progress_x = jp.sign(cmd[0])*mean[0]/jp.maximum(jp.abs(cmd[0]), .04)
        progress_y = jp.sign(cmd[1])*mean[1]/jp.maximum(jp.abs(cmd[1]), .06)
        progress_yaw = jp.sign(cmd[2])*mean[2]/jp.maximum(jp.abs(cmd[2]), .25)
        progress = jp.where(straight, progress_x,
                   jp.where(lateral, progress_y, progress_yaw))
        positive = jp.clip(progress, 0., 1.30)
        shortage = jp.clip((.50-progress)/.50, 0., 1.6)
        reverse = jp.clip(-progress, 0., 1.5)
        overshoot = jp.clip((progress-1.25)/.35, 0., 1.5)
        off_axis = jp.where(straight, jp.abs(mean[1])/.06,
                   jp.where(lateral, jp.abs(mean[0])/.06,
                            jp.linalg.norm(mean[:2])/.05))
        off_axis = jp.clip(off_axis, 0., 1.5)
        yaw = jp.arctan2(data.site_xmat[self._site_id,1,0],
                         data.site_xmat[self._site_id,0,0])
        err = jp.arctan2(jp.sin(yaw-info['command_heading']),
                         jp.cos(yaw-info['command_heading']))
        heading_score = 1./(1.+jp.square(jp.abs(err)/jp.deg2rad(16.)))
        heading_cost = jp.clip(jp.abs(err)/jp.deg2rad(45.), 0., 1.5)
        _, yaw_score = tracking_scores(cmd,mean,
                                  self._config.reward_config.tracking_sigma)
        linear = axis_tracking(cmd,mean,minimum_width=.018,relative_width=.60)

        # IMPORTANT V15 fix: NEVER gate backward/turn velocity rewards on
        # already-perfect alternating gait. V14's gate had erased the
        # backward velocity learning signal before either foot could lift.
        # V20 continued to overrun backward commands and lost stability.
        # A bounded continuous penalty only activates above 1.10x backward
        # target speed; crucially, velocity reward never depends on foot lift.
        backward_overspeed = jp.square(jp.clip((progress-1.10)/.60,0.,1.5))
        r['tracking_lin_vel'] = jp.where(translation,
            linear + 1.02*positive - .52*off_axis - .43*overshoot -
            jp.where(backward,.55*backward_overspeed,0.),0.)
        r['tracking_ang_vel'] = jp.where(translation,
            1.15*heading_score - .35*jp.clip(jp.abs(mean[2])/.35,0.,1.5),
            jp.where(turning, yaw_score + 1.03*positive -
                     .85*off_axis - .65*overshoot,r['tracking_ang_vel']))

        # Gait is rewarded separately from velocity. Missing lift and
        # wrong-side lifting are penalized without clipping progress to zero.
        r['stand_still'] = jp.where(active,
            .50*shortage + .22*reverse + .33*off_axis +
            jp.where(nonforward,.70,.35)*misses +
            .48*neither_foot_lift.astype(jp.float32) +
            .90*both_airborne.astype(jp.float32) +
            jp.where(nonforward,.60,.35)*imbalance +
            .53*wrong_foot_airborne +
            jp.where(translation,.55*heading_cost,0.), 0.)

        normals = data.geom_xmat[self._sole_geom_ids,:,:][:,:,2]
        cos_tilt = jp.clip(jp.sum(normals*self._home_sole_normals,axis=-1),-.999999,1.)
        tilt = jp.arccos(cos_tilt)
        excessive = jp.mean(jp.clip((tilt-jp.deg2rad(11.))/jp.deg2rad(25.),0.,1.))
        r['stand_still'] = r['stand_still'] + .48*excessive
        r['roll_stability'] = r['roll_stability'] + .60*excessive
        # The untouched course evaluator enforces action_delta_rms <= 0.25.
        # Penalize first and second action differences smoothly, without
        # any inference-time low-pass filter or ABI modifications.
        change = jp.sqrt(jp.mean(jp.square(action-info['last_act'])))
        jerk = jp.sqrt(jp.mean(jp.square(action - 2.*info['last_act'] + info['last_last_act'])))
        r['action_rate'] = (r['action_rate']
                            + 1.20*jp.clip((change-.15)/.17,0.,2.0)
                            + .40*jp.clip((jerk-.18)/.20,0.,2.0))

        # V17/V18: measure COMPLETED airborne swings, not just instantaneous lift.
        # Project world foot positions onto the heading-locked commanded axis.
        # For translation, measured excursion is ground-referenced horizontal
        # foot travel between lift-off and landing; it is NOT joint-angle range.
        phase_axis = jp.argmax(jp.abs(cmd))
        command_mode = jp.where(active,(phase_axis + 1)*jp.sign(cmd[phase_axis]),0).astype(jp.int32)
        changed = command_mode != info['v17_command_mode']
        prev_air = jp.where(changed,jp.zeros((2,),dtype=jp.bool_),info['v17_prev_airborne'])
        air = (~contact) & active
        new_air = air & ~prev_air
        old_air = air & prev_air
        theta = info['command_heading']
        c, s = jp.cos(theta), jp.sin(theta)
        foot_xy = data.geom_xpos[self._sole_geom_ids, :2]
        foot_fwd = c*foot_xy[:,0] + s*foot_xy[:,1]
        foot_lat = -s*foot_xy[:,0] + c*foot_xy[:,1]
        foot_coord = jp.where(straight,foot_fwd,foot_lat)
        min_coord = jp.where(new_air,foot_coord,
                    jp.where(old_air,jp.minimum(info['v17_swing_min'],foot_coord),
                                      info['v17_swing_min']))
        max_coord = jp.where(new_air,foot_coord,
                    jp.where(old_air,jp.maximum(info['v17_swing_max'],foot_coord),
                                      info['v17_swing_max']))
        above_ground = jp.maximum(clearance,0.)
        peak = jp.where(new_air,above_ground,
               jp.where(old_air,jp.maximum(info['v17_swing_peak'],above_ground),
                                 info['v17_swing_peak']))
        frames = jp.where(new_air,1.,jp.where(old_air,info['v17_swing_frames']+1.,
                                           info['v17_swing_frames']))
        landed = prev_air & contact & active & (~changed)
        stride = jp.maximum(info['v17_swing_max']-info['v17_swing_min'],0.)
        peak_at_landing = info['v17_swing_peak']
        valid_lift = landed & (info['v17_swing_frames'] >= 3.) & (peak_at_landing >= .006)
        valid_stride = valid_lift & translation & (stride >= .010)

        # Reset rolling statistics upon a new command axis/sign so that a
        # backward step cannot be compared to a preceding forward step.
        ss = jp.where(changed,0.,info['v17_stride_seen'])
        se = jp.where(changed,0.,info['v17_stride_ema'])
        hs = jp.where(changed,0.,info['v17_height_seen'])
        he = jp.where(changed,0.,info['v17_height_ema'])
        se_new = jp.where(valid_stride,jp.where(ss>0.,.78*se+.22*stride,stride),se)
        ss_new = jp.where(valid_stride,jp.minimum(ss+1.,10.),ss)
        he_new = jp.where(valid_lift,jp.where(hs>0.,.78*he+.22*peak_at_landing,
                                             peak_at_landing),he)
        hs_new = jp.where(valid_lift,jp.minimum(hs+1.,10.),hs)
        info['v17_prev_airborne'] = air
        info['v17_swing_min'] = min_coord
        info['v17_swing_max'] = max_coord
        info['v17_swing_peak'] = peak
        info['v17_swing_frames'] = jp.where(landed,0.,frames)
        info['v17_stride_ema'] = se_new
        info['v17_stride_seen'] = ss_new
        info['v17_height_ema'] = he_new
        info['v17_height_seen'] = hs_new
        info['v17_command_mode'] = command_mode

        both_stride = jp.all(ss_new >= 1.)
        both_height = jp.all(hs_new >= 1.)
        stride_mean = .5*(se_new[0]+se_new[1])
        height_mean = .5*(he_new[0]+he_new[1])
        stride_gap = jp.where(both_stride,
                     jp.clip(jp.abs(se_new[0]-se_new[1])/jp.maximum(stride_mean,.030),0.,1.5),0.)
        height_gap = jp.where(both_height,
                     jp.clip(jp.abs(he_new[0]-he_new[1])/jp.maximum(height_mean,.025),0.,1.5),0.)
        target_stride = jp.where(straight,jp.clip(.80*jp.abs(cmd[0]),.028,.063),
                         jp.clip(.80*jp.abs(cmd[1]),.035,.075))
        target_height = jp.where(straight,.039,jp.where(lateral,.033,.038))
        stride_floor = jp.where(both_stride,
                        jp.clip(jp.minimum(se_new[0],se_new[1])/target_stride,0.,1.),0.)
        height_floor = jp.where(both_height,
                        jp.clip(jp.minimum(he_new[0],he_new[1])/target_height,0.,1.),0.)
        # Reward each leg reaching the commanded physical stride, not simply
        # shrinking the longer leg to match a stationary one.
        reach = jp.exp(-jp.square((stride-target_stride)/.027))
        event_match = .5*jp.sum(valid_stride.astype(jp.float32)*reach)
        previous_valid = valid_stride & (ss > 0.)
        step_jitter = .5*jp.sum(previous_valid.astype(jp.float32)*
                     jp.clip(jp.abs(stride-se)/jp.maximum(se,.028),0.,1.5))
        swing_travel = jp.maximum(max_coord-min_coord,0.)
        phase_travel = jp.mean((air & expected_swing).astype(jp.float32)*
                             jp.clip(swing_travel/jp.maximum(target_stride,.025),0.,1.))
        overswing = .5*jp.sum(valid_stride.astype(jp.float32)*
                   jp.clip((stride-1.65*target_stride)/jp.maximum(target_stride,.028),0.,1.5))
        r['imitation'] = r['imitation'] + jp.where(translation,
                 .21*phase_travel + .47*stride_floor + .29*height_floor + .28*event_match,
                 jp.where(turning,.25*height_floor,0.))
        # Left-lateral weak-foot imbalance remains the largest gait bottleneck.
        # Apply extra pressure only AFTER both feet have actually completed swings.
        left_lateral = lateral & (cmd[1] > 0.)
        r['stand_still'] = r['stand_still'] + jp.where(translation,
                 .49*stride_gap + jp.where(left_lateral,.46,.32)*height_gap +
                 .27*step_jitter + .23*overswing,
                 jp.where(turning,.31*height_gap,0.))

        # V18: bound the path from the command start, not only the averaged
        # velocity. The course checker limits maximum cross-track displacement
        # (translation) and turning radius (yaw). Heading is latched in info.
        # 'changed' from V17 is true for first active command, axis/sign swaps,
        # and active->idle. Use it to reset the position anchor deterministically.
        xy = data.qpos[:2]
        origin = jp.where(changed, xy, info['v18_anchor_xy'])
        info['v18_anchor_xy'] = origin
        displacement = xy - origin
        along = c*displacement[0] + s*displacement[1]
        sideways = -s*displacement[0] + c*displacement[1]
        cross_offset = jp.where(straight, jp.abs(sideways), jp.abs(along))
        turn_radius = jp.linalg.norm(displacement)
        # Start exerting pressure before the unchanged 5cm / 8cm gates.
        cross_excess = jp.clip((cross_offset-.026)/.046, 0., 2.)
        radius_excess = jp.clip((turn_radius-.034)/.070, 0., 2.)
        # Gentle path pressure, well below the unstable V19 recenter scheme.
        # Retain V18's direction-independent baseline for forward/right.
        cross_weight = jp.where(backward,.72,
                       jp.where(left_lateral,.70,.67))
        r['stand_still'] = r['stand_still'] + jp.where(translation,
                              cross_weight*cross_excess,
                              jp.where(turning, .94*radius_excess, 0.))

        # V17 proved that both feet can swing, but backward/left/turns lift one
        # foot much higher. Do not raise the shorter foot blindly: cap
        # unnecessary extra height and increase completed-swing symmetry.
        upper = jp.where(backward,.052,
                jp.where(lateral,.043,
                jp.where(turning,.063,.056)))
        over_lift = jp.mean(airborne*jp.clip((clearance-upper)/.030,0.,1.6))
        extra_balance = jp.where(backward,.37*height_gap,
                        jp.where(lateral,.39*height_gap,
                        jp.where(turning,.36*height_gap,0.)))
        r['stand_still'] = r['stand_still'] + jp.where(active,
                               .44*over_lift + extra_balance,0.)

        r['alive'] = r['alive']*jp.where(active,.85,1.)

        # V22 backward specialist: preserve an uncoupled speed signal while
        # strongly disincentivising overspeed and side drift.
        back_err = jp.square(jp.clip((progress-1.0)/.50,-2.,2.))
        back_side = jp.square(jp.clip(jp.abs(mean[1])/.045,0.,2.))
        r['tracking_lin_vel'] = r['tracking_lin_vel'] + jp.where(
            backward, .45*jp.exp(-back_err), 0.)
        r['stand_still'] = r['stand_still'] + jp.where(
            backward, .75*jp.square(jp.clip((progress-1.15)/.4,0.,2.))
                      +.35*back_side, 0.)
        return r


def classroom_randomize(model,rng):
    from stability_contact import contact_randomize
    return contact_randomize(model,rng)
