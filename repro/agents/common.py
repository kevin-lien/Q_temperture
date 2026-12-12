import copy
import hashlib
import math
import numpy as np
import torch
from torch import nn


def polyak(source,target,tau):
    with torch.no_grad():
        for p,t in zip(source.parameters(),target.parameters()):
            t.copy_(tau*p+(1-tau)*t)


def gradient_step(loss, optimizers, parameters):
    if not torch.isfinite(loss).all():
        raise FloatingPointError('Nonfinite loss; stop instead of masking NaNs')
    for opt in optimizers:opt.zero_grad()
    loss.backward()
    parameters=list(parameters)
    norms=[p.grad.detach().norm() for p in parameters if p.grad is not None]
    norm=torch.stack(norms).norm() if norms else loss.detach()*0
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite gradient')
    for opt in optimizers:opt.step()
    return float(norm.item())


def tensor_batch(raw, normalizer, device):
    convert=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    return {'state':convert(normalizer.transform(raw['state'],raw['goal'])),
            'next_state':convert(normalizer.transform(raw['next_state'],raw['goal'])),
            'action':convert(raw['action']),'reward':convert(raw['reward']),
            'mask':1-convert(raw['terminated'])}


def q_diagnostics(current, target):
    result = {}
    for name, values in (('q', current.detach()), ('target_q', target.detach())):
        result.update({name+'_mean':values.mean().item(), name+'_std':values.std(unbiased=False).item(),
                       name+'_min':values.min().item(), name+'_max':values.max().item()})
    return result


class Agent(nn.Module):
    def __init__(self,config,method,device):
        super().__init__()
        self.method,self.device=method,torch.device(device)
        self.p=copy.deepcopy(config['methods'][method])
        self.input_dim=config['environment']['observation_dim']+config['environment']['desired_goal_dim']
        self.action_dim=config['environment']['action_dim']
        self.low,self.high=config['environment']['action_low'],config['environment']['action_high']
        self.optimizers={}
        self.counters={'critic_updates':0,'actor_updates':0,'target_updates':0,'temperature_updates':0}
        self.last_metrics={}
        self.last_sampling={}

    def optimizer(self,params,role,weight_decay=0):
        c=self.p['optimizer']
        return torch.optim.Adam(params,lr=c[role+'_lr'],betas=tuple(c['adam_betas']),
                                eps=c['adam_epsilon'],weight_decay=weight_decay)

    def draw(self,replay,demos,normalizer):
        c=self.p['sampling']
        raw=replay.sample(c['online'],c['replacement'])
        online=tensor_batch(raw,normalizer,self.device)
        boot=getattr(self,'bootstrap',None)
        if boot is not None and boot.get('cache'):
            # Query budget: the answer paid for this row at insertion (Replay.boot_action), if any.
            online['teacher_next_action']=torch.as_tensor(raw['boot_action'],dtype=torch.float32,device=self.device)
            online['teacher_valid']=torch.as_tensor(raw['boot_valid'],dtype=torch.bool,device=self.device)
        elif boot is not None:
            # IBRL bootstrap proposal: teacher action at the RAW next state and this row's goal
            # (the HER-relabelled goal for HER rows). Not counted as an executed-step query.
            online['teacher_next_action']=torch.as_tensor(boot['teacher'].actions(raw['next_state'],raw['goal']),
                                                          dtype=torch.float32,device=self.device)
        trace={'online_count':len(raw['row_id']),
               'online_row_ids_sha256':hashlib.sha256(raw['row_id'].tobytes()).hexdigest()}
        if c['demo'] and demos is not None:
            other=demos.sample(c['demo'],c['replacement'])
            demo=tensor_batch(other,normalizer,self.device)
            if boot is not None and boot.get('cache'):
                raise ValueError('The teacher-query budget is defined without fixed demonstrations')
            if boot is not None:
                demo['teacher_next_action']=torch.as_tensor(boot['teacher'].actions(other['next_state'],other['goal']),
                                                            dtype=torch.float32,device=self.device)
            trace.update(demo_count=len(other['row_id']),
                         demo_row_ids_sha256=hashlib.sha256(other['row_id'].tobytes()).hexdigest())
        elif c['demo']:
            if self.method!='qfilter' or (self.p['loss']['lambda2']!=0 and getattr(self,'live_labels',None) is None):
                raise ValueError('Demo method requires the fixed buffer')
            demo=None;trace['demo_count']=0
        else:
            if demos is not None:raise ValueError('TD3 must never receive demonstrations')
            demo=None;trace['demo_count']=0
        self.last_sampling=trace
        return online,demo

    @staticmethod
    def mixed(online,demo):
        # Interleave equal RLPD halves as in the official combine(), concatenate AWAC's unequal halves.
        if online['state'].shape[0]==demo['state'].shape[0]:
            return {k:torch.stack([demo[k],online[k]],dim=1).flatten(0,1) for k in online}
        return {k:torch.cat([online[k],demo[k]],dim=0) for k in online}

    @torch.no_grad()
    def act(self,inputs,stochastic=False):
        x=torch.as_tensor(np.asarray(inputs).reshape(1,-1),dtype=torch.float32,device=self.device)
        action=self.policy_action(x,stochastic)
        if not torch.isfinite(action).all():raise FloatingPointError('Nonfinite policy action')
        return action.cpu().numpy().reshape(-1)

    @torch.no_grad()
    def act_batch(self,inputs,stochastic=False):
        x=torch.as_tensor(np.asarray(inputs),dtype=torch.float32,device=self.device)
        if x.ndim!=2 or x.shape[1]!=self.input_dim:
            raise ValueError('Expected a batch of policy inputs')
        action=self.policy_action(x,stochastic)
        if not torch.isfinite(action).all():raise FloatingPointError('Nonfinite policy action')
        return action.cpu().numpy()

    backend = 'torch'

    @staticmethod
    def peak_device_memory():
        return int(torch.cuda.max_memory_allocated())

    def checkpoint_state(self):
        return {'models':self.state_dict(),'optimizers':{k:o.state_dict() for k,o in self.optimizers.items()},
                'counters':copy.deepcopy(self.counters),'last_metrics':copy.deepcopy(self.last_metrics),
                'last_sampling':copy.deepcopy(self.last_sampling),'method':self.method}

    def restore(self,state):
        if state['method']!=self.method:raise ValueError('Checkpoint algorithm mismatch')
        self.load_state_dict(state['models'])
        for k,o in self.optimizers.items():o.load_state_dict(state['optimizers'][k])
        self.counters=copy.deepcopy(state['counters'])
        self.last_metrics=copy.deepcopy(state['last_metrics'])
        self.last_sampling=copy.deepcopy(state['last_sampling'])


class MLP(nn.Module):
    def __init__(self,inputs,hidden,outputs,kind='default',head_width=None):
        super().__init__()
        self.hidden=nn.ModuleList()
        for width in hidden:
            layer=nn.Linear(inputs,width)
            if kind=='awac':
                nn.init.uniform_(layer.weight,-1/math.sqrt(width),1/math.sqrt(width))
                nn.init.zeros_(layer.bias)
            elif kind=='xavier':
                nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
            self.hidden.append(layer);inputs=width
        self.output=nn.Linear(inputs,outputs)
        if kind=='awac':
            nn.init.uniform_(self.output.weight,-head_width,head_width);nn.init.zeros_(self.output.bias)
        elif kind=='xavier':
            nn.init.xavier_uniform_(self.output.weight);nn.init.zeros_(self.output.bias)

    def features(self,x):
        for layer in self.hidden:x=torch.relu(layer(x))
        return x

    def forward(self,x):return self.output(self.features(x))


class TwinCritic(nn.Module):
    def __init__(self,inputs,action_dim,hidden,kind='default',head_width=None):
        super().__init__()
        self.q1=MLP(inputs+action_dim,hidden,1,kind,head_width)
        self.q2=MLP(inputs+action_dim,hidden,1,kind,head_width)

    def forward(self,state,action):
        x=torch.cat([state,action],dim=-1)
        return torch.stack([self.q1(x).squeeze(-1),self.q2(x).squeeze(-1)])
