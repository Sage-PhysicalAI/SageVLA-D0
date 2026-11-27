import json
from pathlib import Path
from profile98 import Profile98
PROFILE=json.loads(Path(__file__).with_name('dexhand021_profile_v1.json').read_text())
ROBOT=PROFILE['robot_key']
def canonical_mapping():return {r['name']:(r['slot'],r['active']) for r in PROFILE['joints']}
class Native98(Profile98):
 def __init__(self,joint_names,active_joint_names,*,robot_key=ROBOT):super().__init__(PROFILE,joint_names,active_joint_names,robot_key=robot_key)
