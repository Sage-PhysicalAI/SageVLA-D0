"""Candidate name-based native joint bridge. Profile evidence is supplied separately.

No simulator/data/model imports, normalization or hash computation. The caller must
admit a robot-specific profile against asset anatomy and actual runtime names.
"""
import math

class Profile98:
    def __init__(self, profile, joint_names, active_joint_names, *, robot_key):
        if profile['robot_key'] != robot_key:
            raise ValueError('robot_profile_mismatch')
        rows=profile['joints'];self.names=tuple(joint_names)
        mapping={r['name']:r for r in rows}
        if len(mapping)!=len(rows) or len(set(self.names))!=len(self.names) or set(self.names)!=set(mapping):
            raise ValueError('observed_native_joint_names_mismatch')
        slots=[r['slot'] for r in rows]
        if any(type(i)!=int or not (0<=i<16 or 34<=i<98) for i in slots) or len(set(slots))!=len(slots):
            raise ValueError('invalid_or_duplicate_joint_slot')
        for r in rows:
            if r['sign'] not in (-1,1) or type(r['active'])!=bool:
                raise ValueError('explicit_axis_sign_and_active_mask_required')
            if r['kind']=='arm':
                valid=range(0,7) if r['side']=='left' else range(8,15) if r['side']=='right' else ()
            elif r['kind']=='aux_wrist':
                prefix='l_' if r['side']=='left' else ''
                allowed={prefix+'WRJ2':6 if r['side']=='left' else 14,prefix+'WRJ1':7 if r['side']=='left' else 15}
                if robot_key!='multi_ur5_shadow_hand_with_flange' or r['name'] not in allowed or r['role']!='native_shadow_'+r['name'].removeprefix('l_'):raise ValueError('unsupported_auxiliary_wrist')
                valid=(allowed[r['name']],)
            elif r['kind']=='hand':
                valid=range(34,66) if r['side']=='left' else range(66,98) if r['side']=='right' else ()
            else:raise ValueError('joint_kind_required')
            if r['slot'] not in valid:raise ValueError('anatomical_side_block_mismatch')
        expected={r['name'] for r in rows if r['active']}
        if len(active_joint_names)!=len(set(active_joint_names)) or set(active_joint_names)!=expected or not expected:
            raise ValueError('runtime_active_joints_mismatch')
        self.slots=tuple(mapping[n]['slot'] for n in self.names)
        self.signs=tuple(mapping[n]['sign'] for n in self.names)
        self.active=tuple(mapping[n]['active'] for n in self.names)
        active_slots={slot for slot,active in zip(self.slots,self.active) if active}
        self.state_mask=tuple(i in self.slots for i in range(98))
        self.action_mask=tuple(i in active_slots for i in range(98))
    @staticmethod
    def values(v,width):
        v=tuple(float(x) for x in v)
        if len(v)!=width or not all(math.isfinite(x) for x in v):raise ValueError('invalid_physical_joint_values')
        return v
    def pack(self,native,*,action=False):
        native=self.values(native,len(self.names));out=[0.0]*98
        for x,slot,sign,active in zip(native,self.slots,self.signs,self.active):
            if active or not action:out[slot]=sign*x
        return out,self.action_mask if action else self.state_mask
    def unpack_action(self,action98,*,active_only=False):
        x=self.values(action98,98)
        return [sign*x[slot] if active else 0.0 for slot,sign,active in zip(self.slots,self.signs,self.active) if active or not active_only]
