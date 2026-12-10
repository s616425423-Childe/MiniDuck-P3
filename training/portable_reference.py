"""Same checked reference arrays, not learned actions or policy weights."""
import jax.numpy as jp
import numpy as np
from classroom_paths import DATA, check_data


class CheckedReference40:
    def __init__(self, probe_directory=None):
        path = DATA/'reference/motion.npz'
        sha = check_data(path)
        with np.load(path,allow_pickle=False) as archive:
            arrays = {key:archive[key].copy() for key in archive.files}
        if arrays['frames'].shape != (180,40,40) or int(arrays['period_steps']) != 40:
            raise ValueError('Wrong reference layout')
        self.home = arrays['home']
        self.commands = jp.asarray(arrays['commands'])
        self.frames = jp.asarray(arrays['frames'])
        self.period, self.fps, self.nb_steps_in_period = .8,50,40
        self.source_sha256 = {str(path):sha}

    def get_reference_motion(self, dx, dy, dtheta, index):
        delta = jp.abs(self.commands-jp.array([dx,dy,dtheta]))
        selected = jp.all(delta == jp.min(delta,axis=0),axis=1)
        return self.frames[jp.argmax(selected),jp.asarray(index,dtype=jp.int32)%40]
