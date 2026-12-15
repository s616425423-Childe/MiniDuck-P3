#!/usr/bin/env python3
"""Select matching reward code and PPO config without overwriting originals without a backup."""
import argparse,hashlib,json,shutil,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SKILLS={
 'base':('experiments/v18/patch/training/classroom_environment.py','experiments/v18/patch/configs/train_3050ti_v18_path_control.json'),
 'left':('experiments/v22/patch/classroom_environment_left.py','experiments/v22/patch/train_3050ti_v22_left.json'),
 'forward':('experiments/v28/patch/classroom_environment_forward.py','experiments/v28/patch/train_3050ti_v28_forward.json'),
 'realservo':('experiments/v29/patch/classroom_environment_realservo.py','experiments/v29/patch/train_3050ti_v29_realservo.json'),
}
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--skill',required=True,choices=SKILLS)
 ap.add_argument('--allow-noncanonical-root',action='store_true',
                 help='Allow this self-contained handoff clone to live beside the original course project.')
 args=ap.parse_args()
 # The handoff repository resolves assets relative to its own root. Keep the
 # canonical path as the safe default, but allow a separate clone so the
 # original training directory is never overwritten.
 if ROOT != Path.home()/'miniducktraining_classroom' and not args.allow_noncanonical_root:
  raise SystemExit('Use ~/miniducktraining_classroom or pass --allow-noncanonical-root for a separate handoff clone. Current '+str(ROOT))
 src,conf=SKILLS[args.skill]
 source=ROOT/src; config_source=ROOT/conf
 if not source.is_file() or not config_source.is_file():raise SystemExit('Missing versioned training patch')
 dest=ROOT/'training/classroom_environment.py';cfg_dest=ROOT/'configs/handoff_active_train.json'
 old=dest.read_bytes() if dest.exists() else b'';new=source.read_bytes()
 if old!=new:
  backup=ROOT/'backups'/('handoff_prepare_'+time.strftime('%Y%m%d_%H%M%S'))
  backup.mkdir(parents=True,exist_ok=False)
  if dest.exists():shutil.copy2(dest,backup/'classroom_environment.py')
  if cfg_dest.exists():shutil.copy2(cfg_dest,backup/'handoff_active_train.json')
  dest.write_bytes(new)
  print('Source backup:',backup)
 cfg_dest.write_bytes(config_source.read_bytes())
 metadata={'skill':args.skill,'source_patch':src,'source_sha256':sha(new),
   'original_config':conf,'config_sha256':sha(cfg_dest.read_bytes()),
   'optimizer_state_restored':False}
 meta=ROOT/'outputs/handoff_active_skill.json';meta.parent.mkdir(parents=True,exist_ok=True)
 meta.write_text(json.dumps(metadata,indent=2)+'\n')
 print('PREPARED:',args.skill, 'source_SHA256',metadata['source_sha256'])
 print('You may now run: python scripts/warmstart_ppo.py --skill '+args.skill+' --samples 2048000 --output outputs/teammate_'+args.skill+'_001')
if __name__=='__main__':main()
