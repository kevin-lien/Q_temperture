"""The five S1-specified methods; no implicit algorithm substitution."""


def build_agent(config, method, device):
    if method in ('sprede','td3','qfilter'):
        from .deterministic import DeterministicAgent
        return DeterministicAgent(config,method,device)
    if method=='awac_r':
        import os
        if os.environ.get('SPRED_AWAC_FAST')=='1':
            # Same algorithm, fewer host/device syncs; see awac_fast.py.
            from .awac_fast import FastAWACAgent
            return FastAWACAgent(config,method,device)
        from .awac import AWACAgent
        return AWACAgent(config,method,device)
    if method=='rlpd':
        import os
        if os.environ.get('SPRED_RLPD_FAST')=='1':
            # Same algorithm, fewer host/device syncs; see rlpd_fast.py.
            from .rlpd_fast import FastRLPDAgent
            return FastRLPDAgent(config,method,device)
        from .rlpd import RLPDAgent
        return RLPDAgent(config,method,device)
    raise ValueError('Unknown method: '+method)
