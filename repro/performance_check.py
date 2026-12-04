"""S3 transfer/diagnostic optimization proof against an archived runtime."""
import copy
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
import unittest

import numpy as np
import torch

from repro.agents import build_agent
from repro.agents.rlpd import RLPDAgent
from repro.agents.common import tensor_batch
from repro.config import METHODS, load_config
from repro.runtime import restore_rng, rng_state, seed_all, write_json
from repro.test_s2 import assert_tree_equal, fixture


def efficient_gradient_step(loss, optimizers, parameters):
    for optimizer in optimizers:
        optimizer.zero_grad()
    loss.backward()
    gradients=[p.grad.detach() for p in parameters if p.grad is not None]
    norm=torch.stack(torch._foreach_norm(gradients)).norm() if gradients else loss.detach()*0
    # One host read verifies both values before any optimizer applies gradients.
    loss_value,norm_value=torch.stack([loss.detach(),norm]).cpu().tolist()
    if not math.isfinite(loss_value) or not math.isfinite(norm_value):
        raise FloatingPointError('Nonfinite loss or gradient; stop before optimizer update')
    for optimizer in optimizers:
        optimizer.step()
    return norm_value


def efficient_q_diagnostics(current,target):
    names=[];values=[]
    for name,tensor in (('q',current.detach()),('target_q',target.detach())):
        names.extend(name+'_'+suffix for suffix in ('mean','std','min','max'))
        values.extend((tensor.mean(),tensor.std(unbiased=False),tensor.min(),tensor.max()))
    return dict(zip(names,torch.stack(values).cpu().tolist()))


@torch.no_grad()
def efficient_polyak(source,target,tau):
    # Three separate operations retain the original float32 rounding. add_(alpha=tau)
    # could fuse multiplication/addition and would not promise bitwise equivalence.
    scaled_sources=torch._foreach_mul(tuple(source.parameters()),tau)
    targets=tuple(target.parameters())
    torch._foreach_mul_(targets,1-tau)
    torch._foreach_add_(targets,scaled_sources)


def prepare_rlpd_batches(agent,replay,demos,normalizer):
    c=agent.p['sampling']
    mixed=[];traces=[]
    for _ in range(agent.p['schedule']['critic_rounds_per_trigger']):
        # Preserve the original alternating NumPy draws, not G online then G demo draws.
        online=replay.sample(c['online'],c['replacement'])
        demo=demos.sample(c['demo'],c['replacement'])
        traces.append({'online_count':len(online['row_id']),'demo_count':len(demo['row_id']),
            'online_row_ids_sha256':hashlib.sha256(online['row_id'].tobytes()).hexdigest(),
            'demo_row_ids_sha256':hashlib.sha256(demo['row_id'].tobytes()).hexdigest()})
        mixed.append({key:np.stack([demo[key],online[key]],axis=1).reshape((-1,)+online[key].shape[1:])
                      for key in ('state','action','reward','next_state','goal','terminated')})
    joined={key:np.concatenate([batch[key] for batch in mixed],axis=0) for key in mixed[0]}
    tensors=tensor_batch(joined,normalizer,agent.device)
    width=c['online']+c['demo']
    return [({key:value[i*width:(i+1)*width] for key,value in tensors.items()},trace)
            for i,trace in enumerate(traces)]


class BatchedRLPD(RLPDAgent):
    def update(self,replay,demos,normalizer):
        self.prepared=iter(prepare_rlpd_batches(self,replay,demos,normalizer))
        return super().update(replay,demos,normalizer)

    def draw(self,replay,demos,normalizer):
        batch,self.last_sampling=next(self.prepared)
        return batch,None

    @staticmethod
    def mixed(online,demo):return online


def reference_agents():
    path=Path('artifacts/s3/performance-check/runtime-before/repro/agents/__init__.py')
    spec=importlib.util.spec_from_file_location('s3_reference_agents',path,
                    submodule_search_locations=[str(path.parent)])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--compile',action='store_true')
    parser.add_argument('--compile-mode',default='default',choices=['default','reduce-overhead'])
    parser.add_argument('--foreach-polyak',action='store_true')
    args=parser.parse_args()
    config=load_config('configs/fetchpush.yaml')
    seed_all(401,config)
    replay,demos,normalizer,_,_=fixture()
    reference=reference_agents()
    # Only this benchmark process is patched; on-disk training files are untouched.
    from repro.agents import common,deterministic,awac,rlpd
    for module in (common,deterministic,awac,rlpd):
        module.gradient_step=efficient_gradient_step
        module.q_diagnostics=efficient_q_diagnostics
        if args.foreach_polyak: module.polyak=efficient_polyak
    report={'normal_regime_parity':{},'timing':{}}
    test=unittest.TestCase()
    for method in METHODS:
        seed_all(402,config)
        old=reference.build_agent(config,method,'cuda:0')
        initial=copy.deepcopy(old.checkpoint_state());state=rng_state()
        old.update(replay,None if method=='td3' else demos,normalizer)
        wanted=copy.deepcopy(old.checkpoint_state());rng_after=rng_state()
        new=BatchedRLPD(config,method,'cuda:0') if method=='rlpd' else build_agent(config,method,'cuda:0')
        new.restore(initial);restore_rng(state)
        new.update(replay,None if method=='td3' else demos,normalizer)
        got=new.checkpoint_state()
        for key in ('models','optimizers','counters','last_sampling','method'):
            assert_tree_equal(test,wanted[key],got[key])
        assert_tree_equal(test,rng_after,rng_state())
        for key in wanted['last_metrics']:
            np.testing.assert_allclose(wanted['last_metrics'][key],got['last_metrics'][key],rtol=1e-5,atol=1e-6)
        report['normal_regime_parity'][method]={'models_optimizers_rng_sampling_exact':True,
                                              'diagnostic_norm_tolerance_rtol':1e-5,
                                              'max_model_difference':0.0}
        if method in ('awac_r','rlpd'):
            variants={'original':old,'optimized':new}
            times={}
            for name,agent in variants.items():
                agent.restore(initial);restore_rng(state)
                torch.cuda.synchronize();start=time.monotonic()
                for _ in range(12):agent.update(replay,demos,normalizer)
                torch.cuda.synchronize();times[name]=(time.monotonic()-start)/12
                if name=='original': timed_rng=rng_state()
            assert_tree_equal(test,old.state_dict(),new.state_dict())
            assert_tree_equal(test,timed_rng,rng_state())
            times['models_and_rng_exact_after_12_triggers']=True
            times['speedup']=times['original']/times['optimized']
            if args.compile and method=='rlpd':
                os.environ['TORCHINDUCTOR_CACHE_DIR']=str(Path('.cache/torchinductor').resolve())
                os.environ['TRITON_CACHE_DIR']=str(Path('.cache/triton').resolve())
                os.environ['TORCHINDUCTOR_COMPILE_THREADS']='1'
                compiled=BatchedRLPD(config,method,'cuda:0')
                compiled.restore(initial);restore_rng(state)
                compiled.critic.forward=torch.compile(compiled.critic.forward,fullgraph=True,mode=args.compile_mode)
                compiled.critic_target.forward=torch.compile(compiled.critic_target.forward,fullgraph=True,mode=args.compile_mode)
                compiled.actor.backbone.forward=torch.compile(compiled.actor.backbone.forward,fullgraph=True,mode=args.compile_mode)
                start=time.monotonic();compiled.update(replay,demos,normalizer)
                torch.cuda.synchronize()
                times['compile_first_update_seconds']=time.monotonic()-start
                maximum=max((wanted['models'][key]-compiled.state_dict()[key]).abs().max().item() for key in wanted['models'])
                times['compiled_one_update_max_parameter_difference']=maximum
                torch.cuda.synchronize();start=time.monotonic()
                for _ in range(12):compiled.update(replay,demos,normalizer)
                torch.cuda.synchronize();times['compiled_seconds_per_trigger']=(time.monotonic()-start)/12
                times['compiled_speedup']=times['original']/times['compiled_seconds_per_trigger']
                print('Compiled candidate:',times,flush=True)
                del compiled
            report['timing'][method]=times
        del old,new,initial,wanted,got
        torch.cuda.empty_cache()
    report['status']='PASS'
    report['algorithm_changes']=False
    report['notes']=['G20 and all sampled rows/order preserved; pretransfer mixed tensor batch once',
                     'Gradient norm reduction and finite checks consolidated; no clipping, epsilon or loss changes',
                     'Q diagnostics copied to CPU together; values are diagnostics, not actor/critic objectives']
    write_json('artifacts/s3/performance-check/comparison.json',report)
    print(report,flush=True)


if __name__=='__main__':main()
