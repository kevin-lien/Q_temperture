"""Official RLKit-style AWAC update with S1's zero-pretrain persistent resampling."""
import copy
import torch
from torch import nn
from ..common import Agent,MLP,TwinCritic,gradient_step,polyak,q_diagnostics


class GaussianPolicy(nn.Module):
    def __init__(self,inputs,actions,c):
        super().__init__()
        self.net=MLP(inputs,c['actor_hidden_dims'],actions,'awac',c['actor_output_weight_uniform_half_width'])
        self.log_std_logits=nn.Parameter(torch.full((actions,),c['std_logits_initial_value']))
        self.minimum,self.maximum=c['log_std_min'],c['log_std_max']

    def forward(self,x):
        mean=torch.tanh(self.net(x))
        log_std=self.minimum+(self.maximum-self.minimum)*self.log_std_logits.sigmoid()
        return torch.distributions.Independent(torch.distributions.Normal(mean,log_std.exp()),1)


def awac_weights(advantage,beta):
    return (torch.softmax(advantage/beta,dim=0)*advantage.numel()).detach()


class AWACAgent(Agent):
    def __init__(self,config,method,device):
        super().__init__(config,method,device)
        n=self.p['network'];o=self.p['optimizer']
        self.actor=GaussianPolicy(self.input_dim,self.action_dim,n).to(self.device)
        self.critic=TwinCritic(self.input_dim,self.action_dim,n['critic_hidden_dims'],'awac',
                               n['critic_output_weight_uniform_half_width']).to(self.device)
        self.critic_target=copy.deepcopy(self.critic)
        self.optimizers['actor']=self.optimizer(self.actor.parameters(),'actor',o['actor_weight_decay'])
        self.optimizers['q1']=self.optimizer(self.critic.q1.parameters(),'critic',o['critic_weight_decay'])
        self.optimizers['q2']=self.optimizer(self.critic.q2.parameters(),'critic',o['critic_weight_decay'])

    def policy_action(self,x,stochastic=False):
        dist=self.actor(x)
        return dist.sample() if stochastic else dist.mean

    def update(self,replay,demos,normalizer):
        online,demo=self.draw(replay,demos,normalizer)
        batch=self.mixed(online,demo)
        dist=self.actor(batch['state'])
        with torch.no_grad():
            # Same two policy draws as RLKit: current V draw, then next target draw.
            sampled=dist.sample()
            next_action=self.actor(batch['next_state']).sample()
            target_q=self.critic_target(batch['next_state'],next_action).min(0).values
            target=self.p['target']['reward_scale']*batch['reward']+self.p['target']['gamma']*batch['mask']*target_q
        current=self.critic(batch['state'],batch['action'])
        critic_loss=(current-target.unsqueeze(0)).square().mean(1).sum()
        with torch.no_grad():
            advantage=current.detach().min(0).values-self.critic(batch['state'],sampled).min(0).values
            weights=awac_weights(advantage,self.p['loss']['beta'])
        actor_loss=-(weights*dist.log_prob(batch['action'])).mean()*self.p['loss']['awr_weight']
        # Detached weights mean the actor graph is independent of the critic optimizer step.
        critic_norm=gradient_step(critic_loss,[self.optimizers['q1'],self.optimizers['q2']],self.critic.parameters())
        actor_norm=gradient_step(actor_loss,[self.optimizers['actor']],self.actor.parameters())
        polyak(self.critic,self.critic_target,self.p['target']['tau'])
        for k in ('critic_updates','actor_updates','target_updates'):self.counters[k]+=1
        self.last_metrics={'critic_loss':critic_loss.detach().item(),'actor_loss':actor_loss.detach().item(),
                           'critic_grad_norm':critic_norm,'actor_grad_norm':actor_norm,
                           **q_diagnostics(current,target),
                           'weight_mean':weights.mean().item(),'weight_max':weights.max().item()}
        return self.last_metrics
