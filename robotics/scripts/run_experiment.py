from pathlib import Path
import sys,json,argparse,time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.env_checker import check_env
from mam_env import MamHandEnv,scripted_action,ROOT

def evaluate(model,episodes=20,kind='ppo',video=False,tactile=True,save_evaluation=True):
    env=MamHandEnv(visual=video,action_mode='residual' if kind.startswith('ppo') else 'direct',tactile=tactile);records=[];frames=[];trace=[]
    env.policy_label={'scripted':'Reference controller','ppo':'Residual PPO | tactile observations','ppo_no_tactile':'Residual PPO | tactile inputs masked','random':'Random control'}[kind]
    for k in range(episodes):
        obs,_=env.reset(seed=3000+k);ret=0;max_penetration=0.;peak_force=0.;max_hold=0;max_hyperextension=0.
        for t in range(250):
            if kind=='scripted':a=scripted_action(env)
            elif kind=='random':a=env.np_random.uniform(-1,1,7)
            else:a=model.predict(obs,deterministic=True)[0]
            obs,r,done,trunc,info=env.step(a);ret+=r
            flexion=[env.data.qpos[env.qids[i]] for i,n in enumerate(env.names) if 'flex' in n]
            max_hyperextension=max(max_hyperextension,float(np.degrees(max(0.,-min(flexion)))))
            max_penetration=max(max_penetration,max([c['penetration_m'] for c in info['self_contacts']] or [0]));peak_force=max(peak_force,info['hand_normal_force_N']);max_hold=max(max_hold,info['hold_steps'])
            if video and k==0:
                if t%2==0:frames.append(env.render())
                trace.append(dict(time_s=env.t*.02,lift_m=info['lift_m'],force_N=info['hand_normal_force_N'],touch=env.tactile_values().tolist(),digits=info['contact_digits'],qpos=env.data.qpos.tolist()))
            if done or trunc:break
        records.append(dict(seed=3000+k,return_=ret,max_proxy_self_penetration_m=max_penetration,max_flexion_hyperextension_deg=max_hyperextension,peak_hand_force_N=peak_force,max_hold_steps=max_hold,**{n:info[n] for n in ['success','lift_m','max_height_m','hold_steps','hand_normal_force_N','contact_digits','table_contact','finite']}))
    if video:
        import imageio.v2 as imageio
        imageio.mimsave(ROOT/'results'/f'{kind}_grasp_lift.mp4',frames,fps=25,codec='libx264',quality=8)
        imageio.imwrite(ROOT/'results'/f'{kind}_grasp_lift.png',frames[len(frames)*3//4])
        (ROOT/'results'/f'{kind}_trace.json').write_text(json.dumps(trace,indent=2))
    env.close()
    result=dict(policy=kind,episodes=episodes,successes=sum(r['success'] for r in records),
        successes_with_proxy_overlap_at_most_1mm=sum(r['success'] and r['max_proxy_self_penetration_m']<=.001 for r in records),
        physics_timestep_s=float(env.model.opt.timestep),control_period_s=.02,action_mode=env.action_mode,records=records)
    if save_evaluation:(ROOT/'results'/f'{kind}_evaluation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=120000);p.add_argument('--mode',choices=['train','evaluate','baseline','check','render'],default='train');p.add_argument('--video',action='store_true');p.add_argument('--episodes',type=int,default=20);p.add_argument('--no-tactile',action='store_true');p.add_argument('--resume',action='store_true');args=p.parse_args()
    torch.set_num_threads(2)
    if args.mode=='check':
        env=MamHandEnv();check_env(env,warn=True);print('Gymnasium environment check passed');return
    if args.mode=='baseline':
        evaluate(None,args.episodes,'scripted',args.video);evaluate(None,args.episodes,'random',False);return
    checkpoint=ROOT/('results/ppo_no_tactile' if args.no_tactile else 'results/ppo_tactile')
    if args.mode=='render':
        if not args.no_tactile:evaluate(None,1,'scripted',True,save_evaluation=False)
        model=PPO.load(checkpoint,device='cpu')
        evaluate(model,1,'ppo_no_tactile' if args.no_tactile else 'ppo',True,tactile=not args.no_tactile,save_evaluation=False)
        return
    if args.mode=='train':
        env=Monitor(MamHandEnv(tactile=not args.no_tactile),str(ROOT/('results/train_no_tactile_monitor.csv' if args.no_tactile else 'results/train_monitor.csv')))
        model=PPO.load(checkpoint,env=env,device='cpu') if args.resume else PPO('MlpPolicy',env,seed=17,n_steps=1024,batch_size=128,n_epochs=5,learning_rate=3e-4,gamma=.99,policy_kwargs=dict(net_arch=[128,128],log_std_init=-.7),verbose=1,device='cpu',tensorboard_log=str(ROOT/'results/tensorboard'))
        initial_steps=model.num_timesteps;started=time.time();model.learn(total_timesteps=args.steps,reset_num_timesteps=not args.resume);model.save(checkpoint)
        (ROOT/('results/training_no_tactile_run.json' if args.no_tactile else 'results/training_run.json')).write_text(json.dumps(dict(requested_steps=args.steps,actual_steps=model.num_timesteps,initial_steps=initial_steps,additional_steps=model.num_timesteps-initial_steps,resumed=args.resume,elapsed_s=time.time()-started,seed=17,algorithm='Residual PPO',action_mode='residual',tactile=not args.no_tactile,device='cpu',physics_timestep_s=float(env.model.opt.timestep),contact_solref=env.model.geom_solref[0].tolist(),contact_solimp=env.model.geom_solimp[0].tolist()),indent=2));env.close()
    else:model=PPO.load(checkpoint,device='cpu')
    evaluate(model,args.episodes,kind='ppo_no_tactile' if args.no_tactile else 'ppo',video=args.video,tactile=not args.no_tactile)
if __name__=='__main__':main()
