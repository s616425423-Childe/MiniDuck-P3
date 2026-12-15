# V29 Real-servo dynamics pilot

## Purpose

V29 is a research-only forward-gait continuation from the real V28 forward PPO checkpoint. It responds to the three 2026-12-15 MiniDuck hardware logs. It does **not** claim hardware acceptance.

The three uploaded logs contain 1,165, 367 and 668 active-gait control records. During every active record, the two foot switches remained `[1, 1]`. Target-to-measured-joint cross-correlation peaks were approximately 120–301 ms depending on joint. Measured joint-speed maxima were about 1.15–1.84 rad/s, while the sent target changed at up to about 5.2 rad/s.

## Changes relative to V28

1. Preserve V28's 75-D actor observation, 10-D action, joint order, home pose, 40-tick phase, command routing and reward terms.
2. Add a per-joint first-order servo-target response inside the 500 Hz MJX substeps. The previous filtered target is held in `data.ctrl`, so no new actor feature or JAX info/PyTree key is introduced.
3. Add conservative per-joint target slew limits derived from the measured joint-speed envelope. A moderate load factor slows the target response when the simulated actuator is working near its force limit.
4. Reuse the ordinary domain randomization plus the checked six-plant mixture. Do not apply V28's extra 1.5x-gain / left-knee-resistance contact special case; that asymmetric resistance was an unverified hypothesis, not a measured property of this robot.
5. Keep the binary geometric contact observation. The hardware switches passed the hand-lift test, and all three runs reported continuous double contact; adding random false contact flips would obscure the main actuator mismatch.

The effective time constants are hypotheses derived from periodic target/q traces, not identified internal STS3215 PID parameters. They are deliberately exposed in this version's patch/config so they can be revised after a better unloaded/loaded step-response capture.

## Important actuator XML discrepancy

The current GitHub `main` source used by the training package,
`training/adapted/playground/open_duck_mini_v2/xmls/open_duck_mini_v2_no_head.xml`,
declares `kp=13.37`, `kv=0.0`, and `forcerange="-3.23 3.23"`.
The 2026-12-15 experiment summary cites `kp=17.8` and `forcerange ±3.35`.
V29 intentionally does **not** change XML gains or force limits. Before training, compare the local file and the actual loaded model with the GitHub branch; do not silently train from a different actuator XML.

On the training Ubuntu, inspect the source XML:

```bash
grep -n 'position kp=' \
  training/adapted/playground/open_duck_mini_v2/xmls/open_duck_mini_v2_no_head.xml
```

Then, in the active training Conda environment, inspect the model actually loaded by the environment:

```bash
python - <<'PY'
import sys
sys.path[:0] = ["training", "tools"]
from classroom_environment import ClassroomEnv
env = ClassroomEnv()
print("actuator kp:", env.mj_model.actuator_gainprm[:, 0].tolist())
print("actuator force range:", env.mj_model.actuator_forcerange.tolist())
print("ctrl_dt / sim_dt:", env._config.ctrl_dt, env._config.sim_dt)
PY
```

Do not launch PPO until the loaded values are understood and recorded.

## Prepare and run a small warm-start pilot

Use the original training machine and its exported PPO checkpoint archive. Do not run this on the Orange Pi. Keep your original `~/miniducktraining_classroom` directory untouched; use the separate GitHub handoff clone `~/MiniDuck_GitHub_Team_Handoff_Starter`. The opt-in flag only permits this separate self-contained clone path.

```bash
conda activate miniduck-training
cd ~/MiniDuck_GitHub_Team_Handoff_Starter
git fetch origin
git switch v29-realservo-sim2real
git pull --ff-only

# If this clone does not yet contain the exported PPO weights, import them:
python scripts/import_checkpoints.py \
  --archive /mnt/e/ROSE5720/MiniDuck_Checkpoint_Handoff.tar.gz \
  --project "$PWD"

python scripts/prepare_skill.py --skill realservo --allow-noncanonical-root
```

Inspect the selected source and active config before training:

```bash
cat outputs/handoff_active_skill.json
python - <<'PY'
import json
from pathlib import Path
p=json.loads(Path("configs/handoff_active_train.json").read_text())
print(p["description"])
print(p["experimental_actuator_dynamics"])
print("samples:", p["ppo"]["num_timesteps"])
PY
```

First run the no-training MJX preflight. It only resets the simulator and executes two zero-action steps:

```bash
python scripts/preflight_v29.py
```

Proceed only if it prints `V29_PREFLIGHT_OK` with a 75-D actor observation and 10-D action.

Then run a 2,048,000-new-sample pilot from the V28 forward checkpoint:

```bash
python scripts/warmstart_ppo.py \
  --skill realservo \
  --samples 2048000 \
  --seed 20261215 \
  --output outputs/3050ti_v29_realservo_pilot
```

This is a **weight warm start**, not an exact optimizer/RNG/simulator-state resume. It uses the existing V28 forward PPO checkpoint:
`outputs/3050ti_v28_forward/checkpoints/000006144000`.

## Evaluation with the matched servo model

After the pilot saves a checkpoint, run the additional six-direction servo-lag diagnostic (two floor-friction cases per direction):

```bash
python -m training.official_headless.evaluate_realservo \
  outputs/3050ti_v29_realservo_pilot/checkpoints/000002048000 \
  --output outputs/3050ti_v29_realservo_pilot/evaluate_realservo.json \
  --servo-lag-scale 1.0
```

Repeat with `--servo-lag-scale 0.8` and `1.2` to test a faster/slower response envelope. This diagnostic is not the full 816-case physical-condition suite and is not hardware certification. The original official evaluator remains unchanged.

## Acceptance before any robot test

- Check `run_config.json`: `restored_from` must be the V28 forward checkpoint and `from_random_weights` must be `false`.
- Check `progress.json`: new actor samples must increase and a new checkpoint must exist.
- Evaluate with the V29 real-servo diagnostic evaluator at nominal and stress lag scales. Keep the original official headless evaluator unchanged and report its nominal result separately.
- Require actual forward displacement, both feet's verified lift/touchdown alternation, bounded roll/heading/cross-track drift, and no falls. Reward or joint-target alternation alone is insufficient.
- Do not deploy the resulting ONNX to the physical robot until the simulation gates pass and a separate supervised hardware safety review is completed.

The right-knee/right-ankle sign correction in the Orange Pi runtime is a hardware deployment patch and is not modified by this training branch.
