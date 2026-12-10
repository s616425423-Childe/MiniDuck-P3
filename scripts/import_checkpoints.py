#!/usr/bin/env python3
"""Safe import: validate checksums and paths, never silently overwrite different files."""
import argparse,hashlib,json,tarfile
from pathlib import Path,PurePosixPath

def good(rel):
 p=PurePosixPath(rel)
 return not p.is_absolute() and '..' not in p.parts and rel!='HANDOFF_MANIFEST.json' and rel.startswith(('outputs/','student_models/'))
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--archive',required=True,type=Path);ap.add_argument('--project',type=Path,default=Path.home()/'miniducktraining_classroom');args=ap.parse_args()
 root=args.project.expanduser().resolve();archive=args.archive.expanduser().resolve()
 if not (root/'miniduck.py').is_file():raise SystemExit('Project root missing: '+str(root))
 with tarfile.open(archive,'r:gz') as z:
  m={x.name:x for x in z.getmembers()}
  if 'HANDOFF_MANIFEST.json' not in m:raise SystemExit('Missing manifest')
  manifest=json.load(z.extractfile(m['HANDOFF_MANIFEST.json']))
  if manifest.get('schema')!='miniduck-handoff-v1':raise SystemExit('Unknown handoff schema')
  expected={x['path']:x for x in manifest['files']}
  if set(m)-{'HANDOFF_MANIFEST.json'}!=set(expected):raise SystemExit('Archive entries do not match manifest')
  # Validate all before copying anything
  for rel,meta in expected.items():
   if not good(rel):raise SystemExit('Unsafe path: '+rel)
   member=m[rel]
   if not member.isfile() or member.size!=meta['size']:raise SystemExit('Invalid member size: '+rel)
   data=z.extractfile(member).read()
   if sha(data)!=meta['sha256']:raise SystemExit('Checksum mismatch: '+rel)
   dest=root/rel
   if dest.exists() and (not dest.is_file() or sha(dest.read_bytes())!=meta['sha256']):
    raise SystemExit('Refusing to overwrite different existing file: '+str(dest))
  for rel in expected:
   dest=root/rel
   if not dest.exists():
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_bytes(z.extractfile(m[rel]).read())
 print('IMPORT OK:',len(expected),'files; nothing mismatched; warm-start checkpoints ready.')
if __name__=='__main__':main()
