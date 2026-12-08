"""Native interactive MuJoCo viewer: Space pause, R reset, C controller toggle."""
import argparse,time,json
import numpy as np
import mujoco
import mujoco.viewer
from mam_env import MamHandEnv,scripted_action,ROOT

def main():
    p=argparse.ArgumentParser();p.add_argument('--policy',choices=['scripted','ppo','manual'],default='scripted');p.add_argument('--duration',type=float,default=0);args=p.parse_args()
    env=MamHandEnv(visual=True,randomize=False,action_mode='residual' if args.policy=='ppo' else 'direct');obs,_=env.reset(seed=1000)
    running=[True];control=[args.policy!='manual'];reset=[False]
    model=None
    if args.policy=='ppo':
        from stable_baselines3 import PPO
        model=PPO.load(ROOT/'results/ppo_tactile',device='cpu')
    def key(code):
        if code==32:running[0]=not running[0]
        elif code in [82,114]:reset[0]=True
        elif code in [67,99]:control[0]=not control[0]
    with mujoco.viewer.launch_passive(env.model,env.data,key_callback=key) as viewer:
        viewer.cam.lookat[:]=[0,-.045,.16];viewer.cam.distance=.38;viewer.cam.azimuth=180;viewer.cam.elevation=-15
        viewer.opt.geomgroup[3]=False;viewer.opt.sitegroup[4]=False
        began=time.perf_counter()
        while viewer.is_running():
            if args.duration and time.perf_counter()-began>args.duration:break
            start=time.perf_counter()
            if reset[0]:obs,_=env.reset(seed=1000);reset[0]=False
            if running[0]:
                if control[0]:
                    action=scripted_action(env) if model is None else model.predict(obs,deterministic=True)[0]
                    obs,_,done,trunc,info=env.step(action)
                    if done or trunc:time.sleep(.3);obs,_=env.reset(seed=1000)
                else:mujoco.mj_step(env.model,env.data,nstep=round(.02/env.model.opt.timestep))
            with viewer.lock():env.update_tactile_colors()
            viewer.sync();time.sleep(max(0,.02-(time.perf_counter()-start)))
    if args.duration:
        report=dict(policy=args.policy,requested_duration_s=args.duration,elapsed_s=time.perf_counter()-began,simulated_steps=env.t,finite=bool(np.isfinite(env.data.qpos).all()),closed_cleanly=True,tactile_channels=env.model.nsensordata)
        (ROOT/'results/viewer_smoke.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    env.close()
if __name__=='__main__':main()
