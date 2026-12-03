"""DexVerse v0 closed-loop RGB/proprio evaluation; official termination predicates."""
import argparse,json,os,pathlib,socket,time,traceback
os.environ.setdefault('OMNI_KIT_ACCEPT_EULA','YES')
os.environ.setdefault('PRIVACY_CONSENT','N')
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--start-episode','--episode-start',dest='episode_start',type=int,default=0);p.add_argument('--episodes',type=int,default=5);p.add_argument('--smoke',action='store_true');p.add_argument('--port',type=int,default=19020)
AppLauncher.add_app_launcher_args(p);a=p.parse_args();a.enable_cameras=True
if a.episodes < 1 or a.episode_start < 0:
 p.error('Expected a positive episode count and a nonnegative starting episode')
app=AppLauncher(a).app

def main():
 import inspect,gymnasium as gym,numpy as np,torch
 from adapter98 import Shadow98
 from suite import INSTRUCTIONS
 from export_runtime import export_runtime
 from policy_rpc import send_message,recv_message
 import dexverse.tasks
 from dexverse.tasks.utils import parse_env_cfg
 from isaaclab.managers import TerminationTermCfg
 from dexverse.replay_rigid_object import configure_replay_rigid_objects
 cfg=parse_env_cfg(a.task,device=a.device,num_envs=1)
 cfg.observation_preset='rgb';cfg._apply_observation_preset('rgb')
 terms={n:getattr(cfg.terminations,n) for n in dir(cfg.terminations) if isinstance(getattr(cfg.terminations,n),TerminationTermCfg)}
 if 'success' not in terms:raise ValueError('missing_official_success_term')
 cfg.terminations={};cfg.recorders={};cfg.num_rerenders_on_reset=4
 configure_replay_rigid_objects(cfg.scene)
 env=gym.make(a.task,cfg=cfg).unwrapped
 contract=export_runtime(env)
 package=pathlib.Path(next(iter(dexverse.__path__)))
 if os.environ.get('DEXVERSE_REPO'):
  package=pathlib.Path(os.environ['DEXVERSE_REPO'])/'source/dexverse/dexverse'
 urdf=package/'robot_agents/shadow'
 bridge=Shadow98(contract,urdf);cameras=['rgb_image','left_wrist_rgb_image','right_wrist_rgb_image'] if len(bridge.sides)==2 else ['rgb_image','wrist_rgb_image']
 max_steps=20 if a.smoke else min(1000,int(env.max_episode_length))
 if a.task not in INSTRUCTIONS:raise ValueError('unqualified_task')
 a.output.mkdir(parents=True,exist_ok=True)
 r=env.scene['robot'];allrows=[]
 with socket.create_connection(('127.0.0.1',a.port),timeout=30) as connection:
  connection.settimeout(300)
  def rpc(value):
   send_message(connection,value);out=recv_message(connection)
   if out is None or 'error' in out:raise RuntimeError(str(out))
   return out['result']
  for episode in range(a.episode_start,a.episode_start+a.episodes):
   seed=(900000 if a.smoke else 100000)+episode
   env.reset(seed=seed);rpc({'command':'reset','seed':seed})
   funcs={n:(t.func(cfg=t,env=env) if inspect.isclass(t.func) else t.func) for n,t in terms.items()}
   # Official step-keyed terms clear their episode-local latches at step zero.
   # Evaluate them before the first action, as the source replay tool does.
   for n,func in funcs.items():func(env,**(terms[n].params or {}))
   succeeded=False;failure=None;steps=0;replans=0;max_ik_residual=0.;begin=time.monotonic()
   while steps<max_steps:
    q=r.data.joint_pos[0].detach().cpu().numpy().copy()
    rgb=env.observation_manager.compute_group('rgb')
    images=[rgb[k][0].detach().cpu().numpy()[...,:3].copy() for k in cameras]
    request={'protocol':'dexverse98_v0_v1','task_id':a.task,'state98':bridge.pack_state(q),'state_mask':bridge.mask,'images':images,'sides':list(bridge.sides),'camera_names':cameras}
    actions=rpc({'command':'get_action_chunk','observation':request});replans+=1
    if np.shape(actions)!=(10,98):raise ValueError('wrong_RPC_action_shape')
    # Every delta in the chunk is relative to the observation at this replan.
    native=[bridge.unpack_action(v,q) for v in actions]
    for command,residual in native:
     max_ik_residual=max(max_ik_residual,residual)
     env.step(torch.as_tensor(command,device=env.device).unsqueeze(0));steps+=1
     flags={n:bool(torch.as_tensor(funcs[n](env,**(terms[n].params or {}))).reshape(-1)[0]) for n in terms}
     succeeded=flags['success']
     failure=next((n for n,v in flags.items() if v and n!='success'),None)
     if succeeded or failure or steps>=max_steps:break
    if succeeded or failure:break
   row={'task':a.task,'episode':episode,'seed':seed,'success':succeeded,'steps':steps,'step_budget':int(max_steps),'official_script_max_steps':1000,'environment_max_steps':int(env.max_episode_length),'evaluation_protocol':'official-1000-step-cap','termination':failure,'step_dt':env.step_dt,'replans':replans,'max_ik_pose_residual':max_ik_residual,'seconds':time.monotonic()-begin,'smoke':a.smoke,'error':None}
   with (a.output/'episodes.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   allrows.append(row)
  rpc({'command':'close'})
 (a.output/f'chunk-{a.episode_start:03d}.json').write_text(json.dumps({'passed':True,'episodes':len(allrows),'successes':sum(v['success'] for v in allrows)},indent=2))

if __name__=='__main__':
 code=1
 try:main();code=0
 except Exception as e:
  a.output.mkdir(parents=True,exist_ok=True);(a.output/'PRIMARY.json').write_text(json.dumps({'error':str(e),'primary':traceback.format_exc()}));traceback.print_exc()
 finally:
  import sys
  sys.stdout.flush();sys.stderr.flush();os._exit(code)
