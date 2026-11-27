"""Only transport bound, device placement and local cache isolation differ."""
import argparse, json, os, runpy, sys, time
from pathlib import Path
BENCH = Path(os.environ['BENCH2DEX_ROOT']).resolve()
sys.path.insert(0,str(BENCH))
import script.policy_rpc as rpc
original=rpc.RemotePolicyClient.__init__
def init(self,host,port,timeout_s=180.0):return original(self,host,port,timeout_s=180.0)
rpc.RemotePolicyClient.__init__=init
from isaaclab.app import AppLauncher
app_init=AppLauncher.__init__
def single_gpu(self,launcher_args=None,**kwargs):
    lane=int(os.environ['BENCH_PHYSICAL_GPU'])
    if isinstance(launcher_args,argparse.Namespace):launcher_args=vars(launcher_args)
    launcher_args={} if launcher_args is None else launcher_args
    assert launcher_args['device']=='cuda:0'
    assert len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) == 1
    launcher_args['multi_gpu']=False
    # Per-lane startup selection only: avoid the vendor's all-device
    # IOMMU/P2P diagnostic creating contexts on sibling dedicated GPUs.
    flags=f'--/validate/iommu/enabled=false --/validate/p2p/enabled=false --/renderer/multiGpu/autoEnable=false --/renderer/multiGpu/activeGpus="{lane}"'
    launcher_args['kit_args']=(launcher_args.get('kit_args','')+' '+flags).strip()
    import torch
    assert torch.cuda.device_count()==1
    torch.cuda.set_device(0)
    app_init(self,launcher_args,**kwargs)
    assert self.device_id==0
    assert self._sim_app_config['active_gpu']==lane and self._sim_app_config['physics_gpu']==0 and self._sim_app_config['multi_gpu'] is False
    import carb
    settings=carb.settings.get_settings()
    observed={k:settings.get(k) for k in ['/validate/iommu/enabled','/validate/p2p/enabled','/renderer/multiGpu/activeGpus','/renderer/multiGpu/enabled','/renderer/activeGpu']}
    assert observed['/validate/iommu/enabled'] is False and observed['/validate/p2p/enabled'] is False,observed
    assert str(observed['/renderer/multiGpu/activeGpus'])==str(lane) and observed['/renderer/multiGpu/enabled'] is False,observed
    from viewport_camera_guard_r4 import install
    install(self.app)
    proof=Path(os.environ['BENCH_SIM_GPU_PROOF'])
    proof.write_text(json.dumps({'passed':True,'pid':os.getpid(),'physical_gpu':lane,'active_gpu':self._sim_app_config.get('active_gpu') if hasattr(self,'_sim_app_config') else lane,'cuda_device':0,'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'],'multi_gpu':False,'startup_device_settings':observed,'timestamp':time.time()}))
create_app=AppLauncher._create_app
def mapped_create(self):
    lane=int(os.environ['BENCH_PHYSICAL_GPU'])
    self._sim_app_config['active_gpu']=lane
    self._sim_app_config['physics_gpu']=0
    return create_app(self)
AppLauncher._create_app=mapped_create
AppLauncher.__init__=single_gpu
sys.argv[0]=str(BENCH/'run_policy.py')
runpy.run_path(sys.argv[0],run_name='__main__')
