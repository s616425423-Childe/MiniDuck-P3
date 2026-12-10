"""Checked discrete retargeting with the original nearest-command selection."""

import json
from pathlib import Path

import jax.numpy as jp
import numpy as np


class Reference:
    def __init__(self, path, diagnostic=False):
        path = Path(path)
        report = json.loads((path.parent/'report.json').read_text())
        if not report.get('complete') or (not diagnostic and not report.get('usable_for_training')):
            raise ValueError('A complete, feasible full reference is required for training')
        with np.load(path,allow_pickle=False) as archive:
            commands = np.array(archive['commands'])
            frames = np.array(archive['frames'])
            self.home = np.array(archive['home'])
        if frames.shape != (len(commands),27,40) or not np.isfinite(frames).all():
            raise ValueError('Reference layout must remain the original40 channels at27 ticks')
        if not diagnostic and np.prod([len(np.unique(commands[:,axis])) for axis in range(3)])!=len(commands):
            raise ValueError('Training needs the complete reachable Cartesian command grid')
        self.commands = jp.asarray(commands)
        self.frames = jp.asarray(frames)
        self.period, self.fps, self.nb_steps_in_period = .54,50,27

    def get_reference_motion(self, dx, dy, dtheta, i):
        command = jp.array([dx,dy,dtheta])
        # On a complete Cartesian grid this is identical to upstream's three
        # independent argmin selections, including the low-value tie break.
        delta = jp.abs(self.commands-command)
        chosen = jp.all(delta == jp.min(delta,axis=0),axis=1)
        index = jp.argmax(chosen)
        tick = jp.asarray(i,dtype=jp.int32)%27
        return self.frames[index,tick]
