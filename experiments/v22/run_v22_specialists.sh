#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/miniducktraining_classroom"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate miniduck-training
export JAX_PLATFORMS=cuda,cpu
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1
PKG="$HOME/rose5720_v22/ROSE5720_V22_SkillSpecialists"
CURRENT="training/classroom_environment.py"
BACKUP="backups/v22_before_install/classroom_environment.py"
VAL="outputs/v22_specialist_validation"
BASE="$VAL/baseline_v18/policy.onnx"
FINAL="student_models/miniduck_v22_selected.onnx"
EVAL="outputs/evaluation_v22_selected"
VIDEO="outputs/videos_v22_specialists"
[[ -f "$BACKUP" ]] || { echo 'STOP: V22 original source backup missing' >&2; exit 1; }
restore_source() { cp "$BACKUP" "$CURRENT"; }
trap restore_source EXIT
mkdir -p outputs "$VAL"

for skill in backward left; do
  progress="outputs/3050ti_v22_${skill}/progress.json"
  done_train=0
  if [[ -f "$progress" ]]; then
    if python - "$progress" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
assert p.get('complete') is True and p.get('actual_new_actor_samples')==16384000
assert len(p['checkpoints'])==4 and all(Path(x).is_dir() for x in p['checkpoints'])
PY
    then
      done_train=1
    else
      echo "STOP: V22 $skill has interrupted output. Preserve data and repair before rerunning." >&2
      exit 1
    fi
  fi
  if [[ "$done_train" == 0 && -e "outputs/3050ti_v22_${skill}" ]]; then
    echo "STOP: V22 $skill output directory exists but is not complete" >&2; exit 1
  fi
  if [[ "$done_train" == 1 ]]; then
    echo "=== V22 $skill already complete; skip PPO ==="
    continue
  fi
  cp "$PKG/patch/classroom_environment_${skill}.py" "$CURRENT"
  echo "=== V22 $skill: 16,384,000 new PPO samples, V18 warm start ==="
  python -u "$PKG/train_v22_specialist.py" --skill "$skill" 2>&1 | tee "outputs/3050ti_v22_${skill}.console.log"
  restore_source
  python - "$progress" <<'PY'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
assert p.get('complete') is True and p.get('actual_new_actor_samples')==16384000
assert len(p['checkpoints'])==4 and all(Path(x).is_dir() for x in p['checkpoints'])
PY
done
restore_source

# Keep candidate data intact; never run over previous screening or exports.
if [[ -e "$FINAL" || -e "$VIDEO" || -e "$EVAL" || -e "$VAL/selection.json" ]]; then
  echo 'STOP: V22 candidate screening or selected model already exists; refuse overwrite' >&2; exit 1
fi
mkdir -p "$VAL/baseline_v18"
echo 'outputs/3050ti_v18_path_control/checkpoints/000012288000' > "$VAL/baseline_v18/checkpoint.txt"
python miniduck.py export "$(cat "$VAL/baseline_v18/checkpoint.txt")" "$BASE"

validate_one() {
  local name="$1" ckpt="$2" folder="$VAL/$name"
  mkdir -p "$folder"
  printf '%s\n' "$ckpt" > "$folder/checkpoint.txt"
  python miniduck.py export "$ckpt" "$folder/policy.onnx"
  for suite in geometry72 clock96; do
    python -u miniduck.py evaluate --policy "$folder/policy.onnx" --suite "$suite" \
        --output "$folder/$suite.json" 2>&1 | tee "$folder/$suite.console.log"
  done
}
# Baseline comparison uses identical original development suites.
for suite in geometry72 clock96; do
  python -u miniduck.py evaluate --policy "$BASE" --suite "$suite" \
      --output "$VAL/baseline_v18/$suite.json" 2>&1 | tee "$VAL/baseline_v18/$suite.console.log"
done
for skill in backward left; do
  python - "$skill" <<'PY' > "$VAL/.${skill}_checkpoints.txt"
import json,sys
from pathlib import Path
s=sys.argv[1]
p=json.loads((Path('outputs')/f'3050ti_v22_{s}'/'progress.json').read_text())
for i,path in enumerate(p['checkpoints'],1): print(f'{s}_{i:02d} {path}')
PY
  while read -r name ckpt; do
    validate_one "$name" "$ckpt"
  done < "$VAL/.${skill}_checkpoints.txt"
done
python "$PKG/select_v22_experts.py" "$VAL" "$VAL/selection.json"
python "$PKG/build_v22_policy.py" --validation-root "$VAL" \
    --baseline-onnx "$BASE" --output "$FINAL"

full_evaluate() {
  local folder="$1"
  mkdir -p "$folder"
  for suite in geometry72 clock96 pressure120 response48 combined144 history336; do
    if [[ "$suite" == combined144 ]]; then
      python -u miniduck.py evaluate --policy "$FINAL" --suite "$suite" \
         --geometry-reference "$folder/geometry72.json" --output "$folder/$suite.json" \
         2>&1 | tee "$folder/$suite.console.log"
    else
      python -u miniduck.py evaluate --policy "$FINAL" --suite "$suite" \
         --output "$folder/$suite.json" 2>&1 | tee "$folder/$suite.console.log"
    fi
  done
}
full_evaluate "$EVAL"
python "$PKG/confirm_v22_candidate.py" "$VAL/selection.json" "$EVAL" "$VAL/full_decision.json"
selected=$(python - "$VAL/full_decision.json" <<'PY'
import json,sys
print('candidate' if json.load(open(sys.argv[1]))['candidate_accepted'] else 'baseline')
PY
)
if [[ "$selected" == baseline ]]; then
  echo '=== Guardrail: select stable V18; keep rejected candidate separately ==='
  mkdir -p outputs/v22_rejected_candidate
  mv "$FINAL" outputs/v22_rejected_candidate/policy.onnx
  mv "${FINAL%.onnx}.json" outputs/v22_rejected_candidate/policy.json
  mv "$EVAL" outputs/evaluation_v22_rejected_candidate
  cp "$BASE" "$FINAL"
  cp "${BASE%.onnx}.json" "${FINAL%.onnx}.json"
  full_evaluate "$EVAL"
fi

mkdir -p "$VIDEO"
while read -r name vx vy yaw; do
  MUJOCO_GL=egl python miniduck.py record --policy "$FINAL" \
     --seconds 12 --command "$vx" "$vy" "$yaw" --video "$VIDEO/$name.mp4"
done <<'DIRECTIONS'
forward 0.04 0 0
backward -0.04 0 0
left 0 0.06 0
right 0 -0.06 0
turn_left 0 0 0.25
turn_right 0 0 -0.25
DIRECTIONS
python "$PKG/pack_v22_results.py"
echo '=== V22 completed; original V21 source restored ==='
