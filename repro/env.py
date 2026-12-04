"""Pinned goal environment and exact episode-boundary restoration helpers."""
import copy
import numpy as np


def make_env(config, render_mode=None):
    import gymnasium as gym
    import gymnasium_robotics
    name=config['environment']['id']
    if name not in gym.registry:
        gymnasium_robotics.register_robotics_envs()
    env=gym.make(name,render_mode=render_mode)
    assert env.spec.max_episode_steps==config['environment']['horizon']
    return env


def environment_state(env):
    base=env.unwrapped
    fields=('qpos','qvel','act','ctrl','mocap_pos','mocap_quat','qacc_warmstart','userdata')
    state={'rng':copy.deepcopy(base.np_random.bit_generator.state),
           'action_rng':copy.deepcopy(env.action_space.np_random.bit_generator.state),
           'goal':base.goal.copy(),'time':float(base.data.time),
           'data':{k:getattr(base.data,k).copy() for k in fields},
           'eq_data':base.model.eq_data.copy(),'wrappers':[]}
    wrapper=env
    while hasattr(wrapper,'env'):
        names=('_elapsed_steps','_has_reset','checked_reset','checked_step','checked_render')
        state['wrappers'].append({k:copy.deepcopy(vars(wrapper)[k]) for k in names if k in vars(wrapper)})
        wrapper=wrapper.env
    return state


def restore_environment(env, state):
    import mujoco
    base=env.unwrapped
    base.np_random.bit_generator.state=copy.deepcopy(state['rng'])
    env.action_space.np_random.bit_generator.state=copy.deepcopy(state['action_rng'])
    base.goal=state['goal'].copy()
    base.model.eq_data[:]=state['eq_data']
    base.data.time=state['time']
    for k,v in state['data'].items():getattr(base.data,k)[:]=v
    mujoco.mj_forward(base.model,base.data)
    # mj_forward can overwrite warm-start values.
    base.data.qacc_warmstart[:]=state['data']['qacc_warmstart']
    wrapper=env
    for fields in state['wrappers']:
        for key,value in fields.items():setattr(wrapper,key,value)
        wrapper=wrapper.env
