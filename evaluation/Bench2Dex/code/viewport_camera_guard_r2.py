"""Restore a missing default UI viewport camera; sensor cameras and physics are untouched."""
import json,os,time
from pathlib import Path

def ensure_default_camera(stage,camera_prim_path='/OmniverseKit_Persp'):
    from pxr import UsdGeom
    assert camera_prim_path=='/OmniverseKit_Persp'
    if not stage.GetPrimAtPath(camera_prim_path).IsValid():
        UsdGeom.Camera.Define(stage,camera_prim_path)
        return True
    return False

def install(app, records=None):
    from isaaclab.sim import SimulationContext
    from isaacsim.core.utils.stage import get_current_stage
    from omni.kit.viewport.utility import get_active_viewport
    from pxr import UsdGeom
    original=SimulationContext.set_camera_view
    def stable_view(self,eye,target,camera_prim_path='/OmniverseKit_Persp'):
        if camera_prim_path=='/OmniverseKit_Persp' and (self._has_gui or self._offscreen_render or self._render_viewport):
            viewport=get_active_viewport()
            if viewport is not None:
                created=False;updates=0
                for _ in range(12):
                    stage=get_current_stage()
                    if viewport.stage==stage and stage.GetPrimAtPath(camera_prim_path).IsValid():break
                    app.update();updates+=1
                stage=get_current_stage()
                if viewport.stage!=stage:raise RuntimeError('viewport_stage_not_current_after_bounded_updates')
                if not stage.GetPrimAtPath(camera_prim_path).IsValid():
                    created=ensure_default_camera(stage,camera_prim_path)
                if updates or created:
                    row={'timestamp':time.time(),'camera_prim_path':camera_prim_path,'created':created,'app_updates':updates,'sensor_paths_changed':False,'physics_changed':False}
                    if records is not None:records.append(row)
                    if os.environ.get('BENCH_VIEWPORT_REPAIR_PROOF'):
                        with Path(os.environ['BENCH_VIEWPORT_REPAIR_PROOF']).open('a') as f:f.write(json.dumps(row)+'\n')
                    print('[viewport-default-camera-repair] '+json.dumps(row),flush=True)
        return original(self,eye,target,camera_prim_path)
    SimulationContext.set_camera_view=stable_view
