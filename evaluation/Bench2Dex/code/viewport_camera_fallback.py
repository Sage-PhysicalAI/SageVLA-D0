"""Camera repair with a USD fallback for the observed default-UI command failure only."""
import json,os,time
from pathlib import Path
from viewport_camera import ensure_default_camera

def install(app,records=None):
    from viewport_camera import install as install_default_camera
    install_default_camera(app,records)
    from isaaclab.sim import SimulationContext
    original=SimulationContext.set_camera_view
    def stable_view(self,eye,target,camera_prim_path='/OmniverseKit_Persp'):
        try:return original(self,eye,target,camera_prim_path)
        except AttributeError as error:
            import traceback
            frames=traceback.extract_tb(error.__traceback__)
            if camera_prim_path!='/OmniverseKit_Persp' or self._has_gui or str(error)!="'NoneType' object has no attribute 'do'" or not any(f.filename.endswith('/camera_state.py') for f in frames):raise
            from isaacsim.core.utils.stage import get_current_stage
            from pxr import Gf,Sdf,Usd,UsdGeom
            stage=get_current_stage();ensure_default_camera(stage,camera_prim_path)
            prim=stage.GetPrimAtPath(camera_prim_path);assert prim.GetTypeName()=='Camera'
            position=Gf.Vec3d(*map(float,eye));look=Gf.Vec3d(*map(float,target));direction=look-position
            assert direction.GetLength()>0
            up=Gf.Vec3d(0,1,0) if abs(direction[0])+abs(direction[1])<1e-10 else Gf.Vec3d(0,0,1)
            matrix=Gf.Matrix4d(1).SetLookAt(position,look,up).GetInverse()
            with Usd.EditContext(stage,stage.GetSessionLayer()):
                assert stage.GetSessionLayer().permissionToEdit
                transform=prim.CreateAttribute('xformOp:transform:default_ui_recovery',Sdf.ValueTypeNames.Matrix4d)
                assert transform.Set(matrix)
                assert prim.CreateAttribute('xformOpOrder',Sdf.ValueTypeNames.TokenArray).Set(['xformOp:transform:default_ui_recovery'])
                assert prim.CreateAttribute('omni:kit:centerOfInterest',Sdf.ValueTypeNames.Vector3d,True,Sdf.VariabilityUniform).Set(matrix.GetInverse().Transform(look))
            row={'timestamp':time.time(),'camera_prim_path':camera_prim_path,'fallback':'default_UI_TransformPrimCommand_None_do_USD','sensor_paths_changed':False,'physics_changed':False,'eye':list(eye),'target':list(target)}
            if records is not None:records.append(row)
            if os.environ.get('BENCH_VIEWPORT_REPAIR_PROOF'):
                with Path(os.environ['BENCH_VIEWPORT_REPAIR_PROOF']).open('a') as f:f.write(json.dumps(row)+'\n')
            print('[viewport-default-camera-command-fallback] '+json.dumps(row),flush=True)
    SimulationContext.set_camera_view=stable_view
