"""Gravity-enabled tactile grasp/lift environment. No object attachment constraint."""
from pathlib import Path
import json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco

ROOT=Path(__file__).resolve().parent
class MamHandEnv(gym.Env):
    metadata={'render_modes':['rgb_array'],'render_fps':50}
    def __init__(self,visual=False,tactile=True,randomize=True,render_mode=None,action_mode='residual'):
        self.model=mujoco.MjModel.from_xml_path(str(ROOT/'assets'/('dex5.xml' if visual else 'dex5_fast.xml')))
        self.data=mujoco.MjData(self.model);self.config=json.loads((ROOT/'assets/config.json').read_text())
        self.visual=visual;self.tactile=tactile;self.randomize=randomize;self.renderer=None
        self.action_mode=action_mode
        reference=ROOT/'results/controller_search.json'
        self.reference=np.array(json.loads(reference.read_text())['parameters']) if reference.exists() else np.array([.9,.9,.95,.95,.8,0,0])
        self.names=self.config['joints'];self.qids=np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in self.names])
        self.vids=np.array([self.model.jnt_dofadr[self.model.joint(n).id] for n in self.names])
        self.low=self.model.actuator_ctrlrange[3:,0];self.high=self.model.actuator_ctrlrange[3:,1]
        self.open=np.radians(self.config['open_deg']);self.closed=np.radians(self.config['closed_deg'])
        self.obj=self.model.body('object').id;self.og=self.model.geom('object_geom').id
        self.objq=self.model.jnt_qposadr[self.model.joint('object_free').id]
        self.action_space=spaces.Box(-1,1,(7,),dtype=np.float32)
        self.observation_space=spaces.Box(-np.inf,np.inf,(20+20+105+7+1,),dtype=np.float32)
        self.last_action=np.full(7,-1.0,dtype=np.float32);self.t=0;self.hold=0;self.max_height=0
        self.pad_geoms=[g for g in range(self.model.ngeom) if self.model.geom(g).name and ('_pad' in self.model.geom(g).name or '_tip_shell' in self.model.geom(g).name)]
        self._force=np.zeros(6)
    def tactile_values(self):return self.data.sensordata.copy()
    def _obs(self):
        q=(self.data.qpos[self.qids]-self.low)/(self.high-self.low)*2-1
        tactile=np.clip(self.tactile_values()/5,0,4) if self.tactile else np.zeros(105)
        return np.r_[q,np.clip(self.data.qvel[self.vids]/10,-5,5),tactile,self.last_action,self.t/250].astype(np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);mujoco.mj_resetData(self.model,self.data)
        self.t=0;self.hold=0;self.max_height=0;self.last_action=np.full(7,-1,dtype=np.float32)
        self.data.qpos[self.qids]=self.open
        self.data.ctrl[3:]=self.open;self.data.ctrl[:3]=0
        self.data.qpos[self.objq:self.objq+3]=[0,-.09,.105]
        if self.randomize:
            self.data.qpos[self.objq:self.objq+2]+=self.np_random.uniform(-.003,.003,2)
            self.model.body_mass[self.obj]=self.np_random.uniform(.045,.085)
            self.model.body_inertia[self.obj]=.4*self.model.body_mass[self.obj]*.028**2
            self.model.geom_friction[self.og,0]=self.np_random.uniform(.6,1.1)
            mujoco.mj_setConst(self.model,self.data)
        mujoco.mj_forward(self.model,self.data)
        self.initial_height=float(self.data.xpos[self.obj,2]);self.initial_pos=self.data.xpos[self.obj].copy()
        return self._obs(),self.info()
    def info(self):
        object_contacts=[];self_contacts=[];force=0.;table=False
        for i in range(self.data.ncon):
            c=self.data.contact[i];g1,g2=int(c.geom1),int(c.geom2)
            names=[self.model.geom(g).name or '' for g in [g1,g2]]
            if self.og in [g1,g2]:
                other=g2 if g1==self.og else g1
                if self.model.geom(other).name in ['table','floor']:table=True
                else:
                    mujoco.mj_contactForce(self.model,self.data,i,self._force);force+=abs(self._force[0]);object_contacts.append(self.model.geom(other).name)
            elif all(n not in ['floor','table'] for n in names):
                self_contacts.append(dict(pair=names,penetration_m=max(0.,-float(c.dist))))
        groups=sorted(set(n.split('_')[0] for n in object_contacts if n.split('_')[0] in ['Index','Middle','Ring','Little','Thumb']))
        z=float(self.data.xpos[self.obj,2]);lift=z-self.initial_height
        success=bool(self.hold>=40)
        return dict(height_m=z,lift_m=lift,hand_normal_force_N=force,contact_digits=groups,object_contacts=object_contacts,
                    table_contact=table,self_contacts=self_contacts,success=success,hold_steps=self.hold,
                    max_height_m=self.max_height,finite=bool(np.isfinite(self.data.qpos).all()))
    def step(self,action):
        action=np.clip(np.asarray(action,float),-1,1)
        original_action=action.copy()
        if self.action_mode=='residual':
            reference=scripted_action(self)
            action=np.clip(reference+action*np.r_[np.full(5,.32),[.3,.3]],-1,1)
        # 5 independent closure synergies; all 20 digit joints remain actuated.
        desired=np.zeros(20)
        for i in range(5):
            closure=min((action[i]+1)/2,.985)
            if i==4:closure=min(closure,.94)
            desired[4*i:4*i+4]=self.open[4*i:4*i+4]+closure*(self.closed[4*i:4*i+4]-self.open[4*i:4*i+4])
        self.data.ctrl[3:]=np.clip(desired,self.low,self.high)
        self.data.ctrl[1:3]=action[5:7]*np.radians([4,6])
        # A physical vertical stage lifts after 1.6 s; sphere remains a free body.
        self.data.ctrl[0]=np.clip((self.t*.02-1.6)*.035,0,.07)
        mujoco.mj_step(self.model,self.data,nstep=round(.02/self.model.opt.timestep));self.t+=1
        inf=self.info();lift=inf['lift_m'];self.max_height=max(self.max_height,lift)
        good=lift>.025 and not inf['table_contact'] and len(inf['contact_digits'])>=2
        self.hold=self.hold+1 if good else 0
        n=len(inf['contact_digits']);fn=inf['hand_normal_force_N']
        reward=.3*n+12*np.clip(lift/.05,0,1)+1.5*good-.015*max(0,fn-12)**2
        reward-=.02*np.square(original_action-self.last_action).sum()
        # Penalize meaningful self penetration and loss beyond the stage footprint.
        reward-=200*sum(max(0,c['penetration_m']-.001) for c in inf['self_contacts'])
        terminated=bool(self.data.xpos[self.obj,2]<.025 or not inf['finite'])
        if terminated:reward-=20
        self.last_action=original_action.astype(np.float32)
        return self._obs(),float(reward),terminated,self.t>=250,self.info()
    def update_tactile_colors(self):
        forces=self.tactile_values()
        if self.visual:
            for i,name in enumerate(['Index','Middle','Ring','Little','Thumb']):
                start=15+i*18
                for j in range(3):
                    gid=self.model.geom('cad_'+f'{name}_contact_pad_{j+1}').id
                    self.model.geom_rgba[gid]=heat(forces[start+j*3:start+j*3+3].max())
                self.model.geom_rgba[self.model.geom('cad_'+name+'_fingertip_tactile_array').id]=heat(forces[start+9:start+18].max())
            self.model.geom_rgba[self.model.geom('cad_Palm_tactile_skin').id]=heat(forces[:15].max())
    def render(self):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.model,height=720,width=960)
        cam=mujoco.MjvCamera();cam.lookat[:]=[0,-.045,.16];cam.distance=.38;cam.azimuth=180;cam.elevation=-15
        opt=mujoco.MjvOption();opt.geomgroup[3]=not self.visual;opt.sitegroup[4]=False
        forces=self.tactile_values();self.update_tactile_colors()
        self.renderer.update_scene(self.data,camera=cam,scene_option=opt)
        frame=self.renderer.render()
        from PIL import Image,ImageDraw,ImageFont
        out=Image.new('RGB',(1280,720),(22,27,35));out.paste(Image.fromarray(frame),(0,0));draw=ImageDraw.Draw(out)
        fontpath='C:/Windows/Fonts/segoeui.ttf'
        font=ImageFont.truetype(fontpath,20);small=ImageFont.truetype(fontpath,17)
        draw.text((980,25),'MAM-Hand | tactile grasp',font=font,fill='white')
        draw.text((24,22),getattr(self,'policy_label','DEX5 simulation'),font=font,fill='white')
        draw.text((980,60),'MuJoCo simulation',font=small,fill=(170,190,210))
        info=self.info()
        rows=[(105,f'Time: {self.t*.02:.2f} s'),(135,f'Object lift: {info["lift_m"]*1000:.1f} mm'),(165,f'Hand force: {info["hand_normal_force_N"]:.2f} N'),(195,f'Contact digits: {len(info["contact_digits"])}')]
        if hasattr(self,'audit_closure'):rows=[(105,f'Closure command: {self.audit_closure*100:.0f}%'),(135,'Object removed for this check'),(165,'Long-digit cap: 98.5%'),(195,'Thumb cap: 94.0%')]
        for y,text in rows:draw.text((980,y),text,font=small,fill='white')
        draw.text((980,245),'Maximum taxel force',font=font,fill='white')
        for i,name in enumerate(['Palm','Index','Middle','Ring','Little','Thumb']):
            values=forces[:15] if i==0 else forces[15+(i-1)*18:15+i*18]
            val=float(values.max());y=285+i*51
            draw.text((980,y),f'{name}: {val:.2f} N',font=small,fill=(220,230,240))
            draw.rectangle((980,y+26,1240,y+32),fill=(45,55,70))
            draw.rectangle((980,y+26,980+260*min(val/5,1),y+32),fill=tuple(int(c*255) for c in heat(val)[:3]))
        draw.text((980,620),'Blue: 0 N    Red: 3+ N',font=small,fill=(210,220,230))
        draw.text((980,653),'Synthetic contact-force taxels',font=small,fill=(170,190,210))
        draw.text((980,679),'No physical sensor calibration',font=small,fill=(170,190,210))
        return np.array(out)
    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None

def scripted_action(env):
    ramp=np.clip((env.t*.02-.1)/1.15,0,1)
    return np.r_[env.reference[:5]*ramp*2-1,env.reference[5:]]

def heat(value):
    t=np.clip(value/3,0,1)
    return [np.clip(2*t,0,1),np.clip(2-2*abs(t-.5)*2,0,1),np.clip(1-2*t,0,1),1]
