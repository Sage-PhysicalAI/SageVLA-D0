"""Version2: official pre-settling first condition, current live-pose decode.

No model, environment, GPU, or license initialization occurs on import.
"""
from .native_eval_bridge import NativeChunkPolicy as NativeChunkPolicyV1


class NativeChunkPolicy(NativeChunkPolicyV1):
    def action(self, observation, *, conditioning_observation=None):
        if conditioning_observation is not None:
            if self.executed_steps != 0 or self.chunk is not None:
                raise ValueError('first_condition_only_before_first_native_action')
            # Official LIBERO conditions its first action on set_init_state obs,
            # retained across5 zero settling steps. Its action goal anchor must
            # match that conditioning pose, while decode uses the current pose.
            self._predict(conditioning_observation)
        return super().action(observation)
