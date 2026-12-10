"""Native MuJoCo viewer, headless inference and MP4 recording."""
import argparse
import json
from pathlib import Path
import time
import subprocess
import shutil
import os
import mujoco
import numpy as np
from classroom_paths import ROOT
from preview import Preview


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy',type=Path)
    parser.add_argument('--model-only',action='store_true')
    parser.add_argument('--seconds',type=float,default=0.)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--video',type=Path)
    parser.add_argument('--command',nargs=3,type=float,default=[0,0,0])
    parser.add_argument('--speeds',nargs=3,type=float,default=[.04,.06,.25])
    args=parser.parse_args()
    if not args.model_only and not args.policy:
        parser.error('Export your own policy first and pass --policy, or use --model-only')
    if args.policy and args.model_only:
        parser.error('Choose policy or model-only')
    if (args.headless or args.video) and args.seconds<=0:
        parser.error('Headless/video runs need --seconds > 0')
    sim=Preview(args.policy,args.speeds,args.command)
    # Match keyboard idle: hold home, never advance actor phase with no command.
    original_tick=sim.tick
    was_moving=[False]
    def tick():
        moving=np.max(np.abs(sim.command))>.01
        if sim.session is not None and moving!=was_moving[0]:
            previous=sim.protocol.targets.copy()
            sim.protocol.reset()
            sim.protocol.targets=previous
        was_moving[0]=moving
        if sim.session is not None and not moving:
            target=sim.protocol.target(np.zeros(10,dtype=np.float32))
            sim.protocol.targets=target.copy()
            sim.data.ctrl[:]=target
            for _ in range(10):
                mujoco.mj_step(sim.model,sim.data)
        else:
            original_tick()
    sim.tick=tick
    if not args.video:
        sim.run(args.seconds,args.headless)
        return
    args.video.parent.mkdir(parents=True,exist_ok=True)
    camera=mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.distance,camera.azimuth,camera.elevation=.7,135.,-12.
    if args.video.exists():
        raise FileExistsError(args.video)
    binary=os.environ.get('MINIDUCK_FFMPEG') or shutil.which('ffmpeg')
    if not binary:
        try:
            import imageio_ffmpeg
            binary=imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError as error:
            raise RuntimeError('Install ffmpeg or imageio-ffmpeg==0.6.0') from error
    process=subprocess.Popen([binary,'-hide_banner','-loglevel','error','-f','rawvideo',
        '-pix_fmt','rgb24','-s','800x600','-r','25','-i','-','-an','-vcodec','libx264',
        '-pix_fmt','yuv420p',str(args.video)],stdin=subprocess.PIPE)
    try:
        with mujoco.Renderer(sim.model,height=600,width=800) as renderer:
            for frame in range(round(args.seconds*50)):
                sim.tick()
                if frame%2==0:
                    camera.lookat[:]=sim.data.qpos[:3]+[0,0,.06]
                    renderer.update_scene(sim.data,camera=camera)
                    process.stdin.write(renderer.render().tobytes())
    finally:
        process.stdin.close()
        if process.wait()!=0:
            raise RuntimeError('ffmpeg failed')
    print(json.dumps(dict(video=str(args.video),seconds=args.seconds,hardware_access=False)))


if __name__=='__main__':
    main()
