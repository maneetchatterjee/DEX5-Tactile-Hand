"""Bounded fingertip inverse kinematics using MuJoCo's analytic Jacobian."""
import numpy as np
import mujoco
from scipy.optimize import least_squares

def solve_fingertip(env,digit,target_m,tolerance_m=.0005):
    names=[digit+'_spread']+[f'{digit}_flex_{j}' for j in range(1,4)]
    joints=[env.model.joint(n).id for n in names]
    qi=np.array([env.model.jnt_qposadr[j] for j in joints]);vi=np.array([env.model.jnt_dofadr[j] for j in joints])
    ranges=env.model.jnt_range[joints];site=env.model.site(digit+'_tip').id
    jp=np.zeros((3,env.model.nv));jr=np.zeros_like(jp)
    def residual(q):
        env.data.qpos[qi]=q;mujoco.mj_forward(env.model,env.data)
        return env.data.site_xpos[site]-target_m
    def jacobian(q):
        residual(q);mujoco.mj_jacSite(env.model,env.data,jp,jr,site);return jp[:,vi].copy()
    q0=np.clip(env.data.qpos[qi],ranges[:,0]+1e-7,ranges[:,1]-1e-7)
    result=least_squares(residual,q0,jac=jacobian,bounds=(ranges[:,0],ranges[:,1]),gtol=1e-10,xtol=1e-10,ftol=1e-10,max_nfev=150)
    error=float(np.linalg.norm(residual(result.x)))
    collisions=[c for c in env.info()['self_contacts'] if c['penetration_m']>.0005]
    return dict(joint_names=names,joint_angles_rad=result.x.tolist(),error_m=error,within_joint_limits=bool(np.all(result.x>=ranges[:,0]) and np.all(result.x<=ranges[:,1])),
                collision_proxy_contacts=collisions,success=bool(error<tolerance_m and not collisions),scope='Endpoint IK; trajectory collision checking still required')
