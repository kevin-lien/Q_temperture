"""The five S1-specified methods; no implicit algorithm substitution."""


def build_agent(config, method, device):
    if method in ('sprede','td3','qfilter'):
        from .deterministic import DeterministicAgent
        return DeterministicAgent(config,method,device)
    if method=='awac_r':
        from .awac import AWACAgent
        return AWACAgent(config,method,device)
    if method=='rlpd':
        from .rlpd import RLPDAgent
        return RLPDAgent(config,method,device)
    raise ValueError('Unknown method: '+method)
