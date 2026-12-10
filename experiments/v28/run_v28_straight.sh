#!/usr/bin/env bash
# V28 two independent experts; source restored on exit and all old versions preserved.
set -euo pipefail
cd "$HOME/miniducktraining_classroom"
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate miniduck-training
export JAX_PLATFORMS=cuda,cpu
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest
export OPENBLAS_NUM_THREADS=1
PKG="$HOME/rose5720_v28/ROSE5720_V28_StraightLineExperts"
CURRENT="training/classroom_environment.py"
BACKUP="backups/v28_before_install/classroom_environment.py"
VAL="outputs/v28_straight_validation"
BASE="student_models/miniduck_v22_selected.onnx"
CAND="student_models/miniduck_v28_candidate.onnx"
FINAL="student_models/miniduck_v28_selected.onnx"
CAND_EVAL="outputs/evaluation_v28_candidate"
FINAL_EVAL="outputs/evaluation_v28_selected"
VIDEO="outputs/videos_v28_straight"
[[ -f "$BACKUP" && -f "$BASE" && -f "${BASE%.onnx}.json" ]] || { echo 'V28 not installed / baseline missing' >&2; exit 1; }
restore_source(){ cp "$BACKUP" "$CURRENT"; }
trap restore_source EXIT
# Do not silently overwrite a model from a previous successful or partial run.
for p in "$CAND" "$FINAL" "$CAND_EVAL" "$FINAL_EVAL" "$VIDEO";do
  [[ ! -e "$p" ]] || { echo "STOP: V28 final artifact already exists: $p" >&2;exit 1; }
done
check_suite(){
  python - "$1" "$2" <<'PY_SUITE'
import sys,json
from pathlib import Path
p=Path(sys.argv[1]);n=int(sys.argv[2])
assert p.is_file(),str(p)
x=json.loads(p.read_text())
assert x.get('complete') is True and x.get('thresholds_unchanged') is True
assert len(x['results'])==n
PY_SUITE
}
run_eval(){
  local policy="$1" suite="$2" folder="$3" size
  case "$suite" in
    geometry72)size=72;;clock96)size=96;;pressure120)size=120;;
    response48)size=48;;combined144)size=144;;history336)size=336;;
    *)echo 'Unknown evaluation suite' >&2;exit 1;;
  esac
  mkdir -p "$folder"
  local out="$folder/$suite.json"
  if [[ -e "$out" ]];then
    check_suite "$out" "$size"
    echo "=== Reusing verified: $out ==="
    return 0
  fi
  echo "=== $policy : $suite ==="
  if [[ "$suite" == combined144 ]];then
    check_suite "$folder/geometry72.json" 72
    python -u miniduck.py evaluate --policy "$policy" --suite "$suite" \
      --geometry-reference "$folder/geometry72.json" --output "$out" \
      2>&1 | tee "$folder/$suite.console.log"
  else
    python -u miniduck.py evaluate --policy "$policy" --suite "$suite" \
      --output "$out" 2>&1 | tee "$folder/$suite.console.log"
  fi
  check_suite "$out" "$size"
}
# Reuse only complete independent PPO runs. Do not restart over partial outputs.
for skill in forward backward;do
  progress="outputs/3050ti_v28_$skill/progress.json"
  if [[ -f "$progress" ]];then
    python - "$progress" "$skill" <<'PY_DONE'
import sys,json
from pathlib import Path
x=json.loads(Path(sys.argv[1]).read_text());skill=sys.argv[2]
assert x['complete'] is True
assert x['actual_new_actor_samples']==(8192000 if skill=='forward' else 12288000)
assert len(x['checkpoints'])==4 and all((Path(p)/'ppo_network_config.json').is_file() for p in x['checkpoints'])
PY_DONE
    echo "=== Reusing complete V28 $skill training ==="
  else
    [[ ! -e "outputs/3050ti_v28_$skill" ]] || {
      echo "STOP: incomplete $skill training exists, preserve its checkpoints and ask for resume" >&2;exit 1; }
    cp "$PKG/patch/classroom_environment_$skill.py" "$CURRENT"
    echo "=== Training V28 $skill ==="
    python -u "$PKG/train_v28_skill.py" "$skill" 2>&1 | tee "outputs/3050ti_v28_$skill.console.log"
    restore_source
  fi
done
restore_source
mkdir -p "$VAL"
python - "$VAL/.checkpoint_list.txt" <<'PY_CKPT'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);txt=[]
for skill in ('forward','backward'):
    x=json.loads((Path('outputs')/f'3050ti_v28_{skill}'/'progress.json').read_text())
    assert x['complete'] is True and len(x['checkpoints'])==4
    txt += [f'{skill}_{i:02d} {ckpt}\n' for i,ckpt in enumerate(x['checkpoints'],1)]
if p.exists():
    assert p.read_text()==''.join(txt)
else:
    p.write_text(''.join(txt))
PY_CKPT
# V27 selected is SHA-identical to the guarded V22 baseline; verify again.
python - "$BASE" "student_models/miniduck_v27_selected.onnx" <<'PY_SHA'
import hashlib,sys,json
from pathlib import Path
b,v=[Path(p) for p in sys.argv[1:]]
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert h(b)==h(v)==json.loads(b.with_suffix('.json').read_text())['onnx_sha256']
print('V22 baseline exact SHA:',h(b))
PY_SHA
for suite in geometry72 clock96 history336;do
  case "$suite" in geometry72)n=72;;clock96)n=96;;history336)n=336;;esac
  check_suite "outputs/evaluation_v27_selected/$suite.json" "$n"
done
while read -r label ckpt;do
  folder="$VAL/$label";mkdir -p "$folder"
  if [[ -e "$folder/checkpoint.txt" ]];then
    [[ "$(cat "$folder/checkpoint.txt")" == "$ckpt" ]] || { echo 'Checkpoint collision' >&2;exit 1; }
  else
    printf '%s\n' "$ckpt" > "$folder/checkpoint.txt"
  fi
  if [[ -e "$folder/policy.onnx" ]];then
    python - "$folder/policy.onnx" <<'PY_EXIST'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1]);meta=p.with_suffix('.json')
assert meta.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(meta.read_text())['onnx_sha256']
PY_EXIST
  else
    python miniduck.py export "$ckpt" "$folder/policy.onnx"
  fi
  # history first to flag phase-20 instability and falls.
  for suite in history336 geometry72 clock96;do
    run_eval "$folder/policy.onnx" "$suite" "$folder"
  done
done < "$VAL/.checkpoint_list.txt"
if [[ ! -e "$VAL/selection.json" ]];then
  python "$PKG/select_v28.py" "$VAL" outputs/evaluation_v27_selected "$VAL/selection.json"
fi
chosen=$(python - "$VAL/selection.json" <<'PY_SELECT'
import json,sys
s=json.loads(open(sys.argv[1]).read())['selected']
print('yes' if any(s.values()) else 'no')
PY_SELECT
)
full_eval(){
  local policy="$1" folder="$2"
  for suite in geometry72 clock96 pressure120 response48 combined144 history336;do
    run_eval "$policy" "$suite" "$folder"
  done
}
if [[ "$chosen" == yes ]];then
  echo '=== Building guarded forward/backward specialist ONNX ==='
  python "$PKG/build_v28_policy.py" --selection "$VAL/selection.json" \
    --validation-root "$VAL" --baseline "$BASE" --output "$CAND"
  full_eval "$CAND" "$CAND_EVAL"
  python "$PKG/confirm_v28.py" "$VAL/selection.json" "$CAND_EVAL" \
    outputs/evaluation_v27_selected "$VAL/full_decision.json"
  accept=$(python - "$VAL/full_decision.json" <<'PY_ACCEPT'
import sys,json
print('yes' if json.loads(open(sys.argv[1]).read())['candidate_accepted'] else 'no')
PY_ACCEPT
)
  if [[ "$accept" == yes ]];then
    mv "$CAND" "$FINAL";mv "${CAND%.onnx}.json" "${FINAL%.onnx}.json"
    mv "$CAND_EVAL" "$FINAL_EVAL"
    echo '=== V28 accepted following unchanged 816-case evaluator ==='
  else
    mkdir -p "outputs/v28_rejected_candidate"
    mv "$CAND" "outputs/v28_rejected_candidate/policy.onnx"
    mv "${CAND%.onnx}.json" "outputs/v28_rejected_candidate/policy.json"
    mv "$CAND_EVAL" "outputs/evaluation_v28_rejected_candidate"
    cp "$BASE" "$FINAL";cp "${BASE%.onnx}.json" "${FINAL%.onnx}.json"
    full_eval "$FINAL" "$FINAL_EVAL"
    echo '=== Candidate failed full safety: V22 kept ==='
  fi
else
  python - "$VAL/full_decision.json" <<'PY_DEFAULT'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps(dict(candidate_accepted=False,
    final_decision='v22_baseline',reason='No safe straight-line specialist passed development checks',
    reference=dict(passes=176,falls=18,smooth=816),
    physical_robot_use_authorized=False),indent=2)+'\n')
PY_DEFAULT
  cp "$BASE" "$FINAL";cp "${BASE%.onnx}.json" "${FINAL%.onnx}.json"
  full_eval "$FINAL" "$FINAL_EVAL"
fi
mkdir -p "$VIDEO"
while read -r name vx vy wz;do
  MUJOCO_GL=egl python miniduck.py record --policy "$FINAL" --seconds 12 \
    --command "$vx" "$vy" "$wz" --video "$VIDEO/$name.mp4"
done <<'DIRECTIONS'
forward 0.04 0 0
backward -0.04 0 0
left 0 0.06 0
right 0 -0.06 0
turn_left 0 0 0.25
turn_right 0 0 -0.25
DIRECTIONS
python "$PKG/pack_v28_results.py"
echo '=== V28 complete; restored previous environment, V22 safely preserved ==='
