"""The five S1-specified methods; no implicit algorithm substitution.

SPReD-E, TD3 and Q-filter run on PyTorch (SPReD-E reuses the author's networks).
RLPD and AWAC-r run on JAX. Imports are lazy so a JAX worker never loads the
PyTorch learners (and never initialises a PyTorch CUDA context).
"""

BACKENDS = {'sprede': 'torch', 'td3': 'torch', 'qfilter': 'torch', 'awac_r': 'jax', 'rlpd': 'jax'}
# The YAML must name the implementation that actually runs.
IMPLEMENTATIONS = {
    'sprede': 'author_sprede',
    'td3': 'official_td3_port_with_goal_and_her_adapter',
    'qfilter': 'paper_point_qfilter_on_td3_reconstruction',
    'awac_r': 'official_awac_update_jax_with_persistent_demo_resampling',
    'rlpd': 'official_rlpd_jax_learner_goal_normalization_and_her_adapter',
}


def build_agent(config, method, device):
    if method in IMPLEMENTATIONS and config['methods'][method]['implementation'] != IMPLEMENTATIONS[method]:
        raise ValueError('Configured implementation does not match the learner for ' + method)
    if method in ('sprede', 'td3', 'qfilter'):
        from .deterministic import DeterministicAgent
        return DeterministicAgent(config, method, device)
    if method == 'awac_r':
        from .awac_jax import AWACJaxAgent
        return AWACJaxAgent(config, method, device)
    if method == 'rlpd':
        from .rlpd_jax import RLPDJaxAgent
        return RLPDJaxAgent(config, method, device)
    raise ValueError('Unknown method: ' + method)
