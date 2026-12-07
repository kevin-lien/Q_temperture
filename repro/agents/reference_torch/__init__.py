"""PyTorch RLPD / AWAC-r learners used before the JAX migration.

They are no longer selectable for training. Tests use them as a numerical
oracle: identical weights + identical minibatch + identical noise must give the
same update as the JAX learners (see repro/test_jax_learners.py).
"""


def build_reference(config, method, device):
    if method == 'rlpd':
        from .rlpd import RLPDAgent
        return RLPDAgent(config, method, device)
    if method == 'awac_r':
        from .awac import AWACAgent
        return AWACAgent(config, method, device)
    raise ValueError('No PyTorch reference learner for ' + method)
