#!/usr/bin/env python3
"""Restore V17 training source from V18 install backup; do not delete results."""
from pathlib import Path
import shutil
root=Path.home()/'miniducktraining_classroom'
backup=root/'backups/v18_before_install/classroom_environment.py'
current=root/'training/classroom_environment.py'
if not backup.is_file():raise SystemExit('STOP: V18 source backup missing')
shutil.copy2(backup,current)
print('Restored V17 training source. No results or configs removed.')
