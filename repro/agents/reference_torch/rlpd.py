"""RLPD PyTorch port: symmetric samples, independent LN critics, G:1 updates."""
import copy
import math
import torch
from torch import nn
import torch.nn.functional as F
from ..common import Agent,MLP,gradient_step,polyak,q_diagnostics


class TanhGaussian(nn.Module):
    def __init__(self,inputs,actions,c):
        super().__init__()
        # MLP's final layer is the final hidden feature layer for this backbone.
        self.backbone=MLP(inputs,c['actor_hidden_dims'][:-1],c['actor_hidden_dims'][-1],'xavier')
        width=c['actor_hidden_dims'][-1]
        self.mean=nn.Linear(width,actions);self.log_std=nn.Linear(width,actions)
        for layer in (self.mean,self.log_std):
            nn.init.xavier_uniform_(layer.weight);nn.init.zeros_(layer.bias)
        self.minimum,self.maximum=c['log_std_min'],c['log_std_max']

    def distribution(self,x):
        features=F.relu(self.backbone(x))
        return torch.distributions.Normal(self.mean(features),self.log_std(features).clamp(self.minimum,self.maximum).exp())

    def sample(self,x,deterministic=False):
        dist=self.distribution(x)
        z=dist.mean if deterministic else dist.rsample()
        action=torch.tanh(z)
        log_prob=(dist.log_prob(z)-2*(math.log(2)-z-F.softplus(-2*z))).sum(-1)
        return action,log_prob


class EnsembleCritic(nn.Module):
    def __init__(self,inputs,actions,c):
        super().__init__()
        self.num_critics=c['num_critics'];self.epsilon=c['layer_norm_epsilon']
        dimensions=[inputs+actions]+c['critic_hidden_dims']+[1]
        self.weights=nn.ParameterList();self.biases=nn.ParameterList()
        self.scales=nn.ParameterList();self.offsets=nn.ParameterList()
        for i,(a,b) in enumerate(zip(dimensions[:-1],dimensions[1:])):
            w=nn.Parameter(torch.empty(self.num_critics,a,b))
            for member in w:nn.init.xavier_uniform_(member)
            self.weights.append(w);self.biases.append(nn.Parameter(torch.zeros(self.num_critics,1,b)))
            if i<len(dimensions)-2:
                self.scales.append(nn.Parameter(torch.full((self.num_critics,1,b),c['layer_norm_initial_scale'])))
                self.offsets.append(nn.Parameter(torch.full((self.num_critics,1,b),c['layer_norm_initial_bias'])))

    def forward(self,state,action,indices=None):
        n=self.num_critics if indices is None else len(indices)
        x=torch.cat([state,action],-1).unsqueeze(0).expand(n,-1,-1)
        for i,(w,b) in enumerate(zip(self.weights,self.biases)):
            if indices is not None:w,b=w[indices],b[indices]
            x=x@w+b
            if i<len(self.weights)-1:
                scale,offset=self.scales[i],self.offsets[i]
                if indices is not None:scale,offset=scale[indices],offset[indices]
                x=F.relu(F.layer_norm(x,(x.shape[-1],),eps=self.epsilon)*scale+offset)
        return x.squeeze(-1)


class RLPDAgent(Agent):
    def __init__(self,config,method,device):
        super().__init__(config,method,device)
        self.actor=TanhGaussian(self.input_dim,self.action_dim,self.p['network']).to(self.device)
        self.critic=EnsembleCritic(self.input_dim,self.action_dim,self.p['network']).to(self.device)
        self.critic_target=copy.deepcopy(self.critic)
        self.log_alpha=nn.Parameter(torch.tensor(math.log(self.p['loss']['initial_entropy_temperature']),device=self.device))
        self.optimizers['actor']=self.optimizer(self.actor.parameters(),'actor')
        self.optimizers['critic']=self.optimizer(self.critic.parameters(),'critic')
        self.optimizers['temperature']=self.optimizer([self.log_alpha],'temperature')

    def policy_action(self,x,stochastic=False):return self.actor.sample(x,not stochastic)[0]

    def update(self,replay,demos,normalizer):
        for _ in range(self.p['schedule']['critic_rounds_per_trigger']):
            online,demo=self.draw(replay,demos,normalizer);batch=self.mixed(online,demo)
            with torch.no_grad():
                action,log_prob=self.actor.sample(batch['next_state'])
                indices=torch.randperm(self.p['network']['num_critics'],device=self.device)[:self.p['target']['subset_size']]
                next_q=self.critic_target(batch['next_state'],action,indices).min(0).values
                if self.p['target']['entropy_backup']:next_q-=self.log_alpha.exp()*log_prob
                target=self.p['target']['reward_scale']*batch['reward']+self.p['target']['gamma']*batch['mask']*next_q
            current=self.critic(batch['state'],batch['action'])
            critic_loss=(current-target.unsqueeze(0)).square().mean()
            critic_norm=gradient_step(critic_loss,[self.optimizers['critic']],self.critic.parameters())
            polyak(self.critic,self.critic_target,self.p['target']['tau'])
            self.counters['critic_updates']+=1;self.counters['target_updates']+=1
        for p in self.critic.parameters():p.requires_grad_(False)
        try:
            action,log_prob=self.actor.sample(batch['state'])
            q=self.critic(batch['state'],action).mean(0)
            actor_loss=(self.log_alpha.exp().detach()*log_prob-q).mean()
            entropy=-log_prob.detach().mean()
            actor_norm=gradient_step(actor_loss,[self.optimizers['actor']],self.actor.parameters())
        finally:
            for p in self.critic.parameters():p.requires_grad_(True)
        temperature_loss=self.log_alpha.exp()*(entropy-self.p['loss']['target_entropy'])
        temperature_norm=gradient_step(temperature_loss,[self.optimizers['temperature']],[self.log_alpha])
        self.counters['actor_updates']+=1;self.counters['temperature_updates']+=1
        self.last_metrics={'critic_loss':critic_loss.detach().item(),'actor_loss':actor_loss.detach().item(),
                           'temperature_loss':temperature_loss.detach().item(),'temperature':self.log_alpha.exp().detach().item(),
                           'entropy':entropy.item(),'critic_grad_norm':critic_norm,'actor_grad_norm':actor_norm,
                           'temperature_grad_norm':temperature_norm,**q_diagnostics(current,target)}
        return self.last_metrics
