"""Installed LIBERO20-env protocol control flow, no simulator import.

The caller supplies20 native envs and20 H50/execute10 bridges. Returned rows
require environment.close() to return. Actual worker/process resource exit is a
separate owner gate before scores can be accepted. An infrastructure error yields no rows;
the owner retains its failure/progress receipts and must reconcile before retry.
"""
import copy
import numpy as np

ENV_COUNT = 20
MAX_STEPS = 600
SETTLING_STEPS = 5
SEED = 42


def run_native_vector(env, bridges, init_states, policy_error_type, progress=None):
    if len(bridges) != ENV_COUNT or len(init_states) != ENV_COUNT:
        raise ValueError('native_exact20_initial_states_and_bridges_required')
    if not isinstance(policy_error_type, type) or not issubclass(policy_error_type, Exception):
        raise ValueError('explicit_policy_error_class_required')
    successes = np.zeros(ENV_COUNT, dtype=bool)
    policy_errors = [None] * ENV_COUNT
    success_steps = [None] * ENV_COUNT
    steps = 0
    try:
        # Match the installed evaluate.py ordering exactly.
        env.reset()
        env.seed(SEED)  # Official vector wrapper expands42..61.
        for bridge in bridges:
            bridge.reset()
        initial = copy.deepcopy(env.set_init_state(init_states))
        if len(initial) != ENV_COUNT:
            raise ValueError('native_vector_observation_count')
        live = initial
        for _ in range(SETTLING_STEPS):
            live, _, _, _ = env.step(np.zeros((ENV_COUNT, 7)))
        for steps in range(1, MAX_STEPS + 1):
            actions = np.zeros((ENV_COUNT, 7), dtype=np.float64)
            for i, bridge in enumerate(bridges):
                if policy_errors[i] is not None:
                    continue
                try:
                    if steps == 1:
                        action = bridge.action(live[i], conditioning_observation=initial[i])
                    else:
                        action = bridge.action(live[i])
                    action = np.asarray(action)
                    if action.shape != (7,) or not np.isfinite(action).all() or np.max(np.abs(action)) > 1:
                        raise policy_error_type('native_invalid_policy_action7')
                    actions[i] = action
                except policy_error_type as error:
                    policy_errors[i] = {'error': str(error), 'native_step': steps}
            # Even already-successful slots continue until the vector's break,
            # matching the official done-OR semantics. Invalid-policy slots are
            # settled with zeros and cannot gain new successes afterwards.
            live, _, done, _ = env.step(actions)
            done = np.asarray(done)
            if done.shape != (ENV_COUNT,) or len(live) != ENV_COUNT:
                raise ValueError('native_vector_step_shape')
            for i in range(ENV_COUNT):
                if policy_errors[i] is None and bool(done[i]):
                    if not successes[i]:
                        success_steps[i] = steps
                    successes[i] = True
            if progress is not None:
                progress({'native_steps': steps, 'successes': successes.tolist(),
                          'success_steps': list(success_steps),
                          'policy_errors': copy.deepcopy(policy_errors)})
            if all(successes[i] or policy_errors[i] is not None for i in range(ENV_COUNT)):
                break
    finally:
        # If stepping, sensing, persistence, or close raises, no result rows
        # escape this function and the formal denominator stays incomplete.
        env.close()
    return [{'native_init_state_index': i, 'native_env_seed': SEED + i,
             'success': bool(successes[i]), 'first_success_step': success_steps[i],
             'native_action_steps': steps, 'policy_failure': policy_errors[i],
             'settling_steps_excluded_from_budget': SETTLING_STEPS,
             'max_native_action_steps': MAX_STEPS, 'environment_close_returned': True,
             'resource_exit_acceptance_pending': True}
            for i in range(ENV_COUNT)]
