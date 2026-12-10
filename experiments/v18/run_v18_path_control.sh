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
PKG="$HOME/rose5720_v18/ROSE5720_V18_PathControl"
mkdir -p outputs
printf '
=== V18: 12,288,000 NEW PPO SAMPLES, V17 WARM START ===
'
python -u "$PKG/train_v18_path_control.py" 2>&1 | tee outputs/3050ti_v18_path_control.console.log
CKPT=$(python - <<'PYCP'
import json
from pathlib import Path
p=json.loads(Path('outputs/3050ti_v18_path_control/progress.json').read_text())
assert p['complete'] is True and p['actual_new_actor_samples']==12288000
assert p['restored_from'].endswith('000016384000')
assert Path(p['checkpoints'][-1]).is_dir()
print(p['checkpoints'][-1])
PYCP
)
MODEL=student_models/miniduck_v18_path_control.onnx
VIDEO=outputs/videos_v18_path_control
EVAL=outputs/evaluation_v18_path_control
if [[ -e "$MODEL" || -e "$VIDEO" || -e "$EVAL" ]]; then
 echo 'STOP: V18 output already exists; refusing overwrite' >&2; exit 1
fi
mkdir -p "$VIDEO" "$EVAL"
printf '
=== Export V18 ONNX ===
'
python miniduck.py export "$CKPT" "$MODEL"
printf '
=== Record 6 directions ===
'
while read -r name vx vy yaw; do
 MUJOCO_GL=egl python miniduck.py record --policy "$MODEL" \
   --seconds 12 --command "$vx" "$vy" "$yaw" --video "$VIDEO/$name.mp4"
done <<'DIRECTIONS'
forward 0.04 0 0
backward -0.04 0 0
left 0 0.06 0
right 0 -0.06 0
turn_left 0 0 0.25
turn_right 0 0 -0.25
DIRECTIONS
printf '
=== Course 816-case evaluations (unchanged evaluator) ===
'
for suite in geometry72 clock96 pressure120 response48 combined144 history336; do
 echo "EVALUATE $suite"
 if [[ "$suite" == combined144 ]]; then
   python -u miniduck.py evaluate --policy "$MODEL" --suite "$suite" \
     --geometry-reference "$EVAL/geometry72.json" --output "$EVAL/$suite.json" \
     2>&1 | tee "$EVAL/$suite.console.log"
 else
   python -u miniduck.py evaluate --policy "$MODEL" --suite "$suite" \
     --output "$EVAL/$suite.json" 2>&1 | tee "$EVAL/$suite.console.log"
 fi
done
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json, statistics
expected={'geometry72':72,'clock96':96,'pressure120':120,
          'response48':48,'combined144':144,'history336':336}
root=Path('outputs/evaluation_v18_path_control')
rows=[]
for name,n in expected.items():
 report=json.loads((root/f'{name}.json').read_text())
 assert report.get('complete') and len(report['results'])==n,name
 rows.extend(report['results'])
 print(f"{name}: completed {n}, passes {sum(bool(x.get('task_passed')) for x in report['results'])}")
print('TOTAL:',len(rows),'task passed:',sum(bool(x.get('task_passed')) for x in rows),
      'strict gait acceptance:',sum(bool(x.get('gait_acceptance_passed')) for x in rows),
      'falls:',sum(bool(x.get('fell')) for x in rows),
      'left/right swings:',*[sum(int(x.get('swing_counts',[0,0])[i]) for x in rows) for i in (0,1)])
dest=Path('/mnt/e/ROSE5720/P3_v18_path_control_results.zip')
dest.parent.mkdir(parents=True,exist_ok=True)
if dest.exists(): raise FileExistsError(f'Refusing to overwrite {dest}')
with ZipFile(dest,'w',ZIP_DEFLATED) as z:
 for sub,label in [('outputs/evaluation_v18_path_control','evaluation'),('outputs/videos_v18_path_control','videos')]:
  for f in sorted(Path(sub).glob('*')):
   if f.is_file(): z.write(f,f'{label}/{f.name}')
 for f in Path('student_models').glob('miniduck_v18_path_control.*'):
  z.write(f,f'model/{f.name}')
 for f in Path('outputs/3050ti_v18_path_control').glob('*.json*'):
  z.write(f,f'training/{f.name}')
 config=Path('configs/train_3050ti_v18_path_control.json')
 z.write(config,'training/train_3050ti_v18_path_control.json')
print('RESULT ZIP:', dest)
PY
printf '
V18 workflow complete
'
