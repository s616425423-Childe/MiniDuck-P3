#!/usr/bin/env python3
"""Portable simulation/training CLI. This entry never drives real motors."""
import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE','1')
os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE','false')
os.environ.setdefault('JAX_DEFAULT_MATMUL_PRECISION','highest')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path[:0] = [str(ROOT/'vendor'),str(ROOT/'training'),str(ROOT/'tools')]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['doctor','view','record','evaluate','export','train','preflight'])
    args,tail = parser.parse_known_args()
    # Interpret CLI paths from the student's current directory, not training/.
    entry = {'doctor':ROOT/'tools/doctor.py','view':ROOT/'tools/simulate.py',
        'record':ROOT/'tools/simulate.py','evaluate':ROOT/'training/evaluate_heading_transfer.py',
        'export':ROOT/'training/export_policy.py','train':ROOT/'tools/train.py',
        'preflight':ROOT/'tools/training_preflight.py'}[args.command]
    os.environ.setdefault('JAX_PLATFORMS','cuda,cpu' if args.command in ('train','preflight') else 'cpu')
    if args.command == 'record' and '--video' not in tail:
        parser.error('record requires --video OUTPUT.mp4')
    sys.argv = [str(entry),*tail]
    runpy.run_path(str(entry),run_name='__main__')


if __name__ == '__main__':
    main()
