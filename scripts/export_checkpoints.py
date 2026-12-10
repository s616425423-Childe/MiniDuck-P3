#!/usr/bin/env python3
"""Export actual Brax PPO checkpoints from original Ubuntu machine. No environment cloning."""
import argparse, hashlib, io, json, os, platform, subprocess, tarfile, time
from pathlib import Path

REQUIRED = {
  'v18_base': 'outputs/3050ti_v18_path_control/checkpoints/000012288000',
  'v22_left_02': 'outputs/3050ti_v22_left/checkpoints/000008192000',
  'v28_forward_03': 'outputs/3050ti_v28_forward/checkpoints/000006144000',
}
OPTIONAL = {'v27_backward_seed': 'outputs/3050ti_v27_history_robust/checkpoints/000009216000'}
RUNS = ['3050ti_v18_path_control','3050ti_v22_left','3050ti_v28_forward','3050ti_v27_history_robust']
def sha(b):return hashlib.sha256(b).hexdigest()
def run_cmd(cmd):
 try:return subprocess.check_output(cmd,stderr=subprocess.STDOUT,timeout=12,text=True).strip()[:2000]
 except Exception as e:return str(e)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,default=Path.home()/'miniducktraining_classroom');ap.add_argument('--dest',required=True,type=Path);args=ap.parse_args()
 root=args.project.expanduser().resolve();dst=args.dest.expanduser().resolve()
 if not (root/'miniduck.py').is_file():raise SystemExit('NOT A MINIDUCK PROJECT: '+str(root))
 missing=[];mapping={}
 for label,rel in {**REQUIRED,**OPTIONAL}.items():
  p=root/rel
  if not p.is_dir():
   if label in REQUIRED:missing.append(rel)
   else:print('Optional missing (skip):',rel)
  elif not (p/'ppo_network_config.json').is_file():
   missing.append(rel+' (missing ppo_network_config.json)')
  elif len([x for x in p.rglob('*') if x.is_file()])<=1:
   missing.append(rel+' (checkpoint looks empty)')
  else:mapping[label]=rel
 if missing:raise SystemExit('CANNOT EXPORT FULL HANDOFF. Missing:\n  '+'\n  '.join(missing))
 # Include checkpoint files and small provenance; never include secrets or full history dumps.
 files=[]
 for rel in mapping.values():files.extend(x for x in (root/rel).rglob('*') if x.is_file())
 for name in RUNS:
  if (root/'outputs'/name).is_dir():
   for fname in ('progress.json','run_config.json','policy_contract.json','metrics.jsonl'):
    p=root/'outputs'/name/fname
    if p.is_file():files.append(p)
 for name in ('miniduck_v28_selected.onnx','miniduck_v28_selected.json'):
  p=root/'student_models'/name
  if p.is_file():files.append(p)
 files=sorted(set(files),key=lambda x:x.relative_to(root).as_posix())
 manifest={'schema':'miniduck-handoff-v1','built_at_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
  'source_directory_on_export_machine':str(root), 'required_checkpoints':REQUIRED,'optional_checkpoints_included':list(mapping.keys()),
  'selected_deployment_policy':'models/baseline_v28/miniduck_v28_selected.onnx (in Git code)',
  'optimizer_state_restored':False, 'simulator_state_restored':False,
  'environment':{'python':platform.python_version(),'os':platform.platform(),
                 'pip_list':run_cmd([os.sys.executable,'-m','pip','list','--format=freeze']),
                 'gpu':run_cmd(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'])},
  'files':[]}
 dst.parent.mkdir(parents=True,exist_ok=True)
 if dst.exists():raise SystemExit('Refusing to overwrite: '+str(dst))
 with tarfile.open(dst,'w:gz') as tar:
  for p in files:
   rel=p.relative_to(root).as_posix();data=p.read_bytes()
   manifest['files'].append({'path':rel,'size':len(data),'sha256':sha(data)})
   ti=tarfile.TarInfo(rel);ti.size=len(data);ti.mode=0o644;ti.mtime=0
   tar.addfile(ti,io.BytesIO(data))
  b=(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n').encode('utf8')
  ti=tarfile.TarInfo('HANDOFF_MANIFEST.json');ti.size=len(b);ti.mode=0o644;ti.mtime=0
  tar.addfile(ti,io.BytesIO(b))
 print('EXPORT OK:',dst,'size',dst.stat().st_size,'files',len(files))
 print('SHA256:',sha(dst.read_bytes()))
 print('NOTE: package contains trained weights; store in private Release/team drive, not ordinary Git history.')
if __name__=='__main__':main()
