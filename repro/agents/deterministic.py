"""SPReD-E author-network adapter; TD3 official update; point Q-filter reconstruction."""
import copy
import math
import torch
import torch.nn.functional as F
import SPReD as author
from .common import Agent,TwinCritic,gradient_step,polyak,q_diagnostics


def exponential_weight(advantage,beta):
    """Evaluate only the nonsaturated ramp: avoids exp/ratio overflow, keeps its gradient.

    beta=0 is the disclosed S1 limit convention. Boundary derivatives at A=0
    and A=beta*ln2 match torch.clamp's original convention for positive beta.
    """
    if not torch.isfinite(advantage).all() or not torch.isfinite(beta).all() or (beta<0).any():
        raise FloatingPointError('Invalid advantage/IQR')
    weight=torch.where(advantage>0,torch.ones_like(advantage),torch.zeros_like(advantage))
    ramp=(beta>0)&(advantage>=0)&(advantage<=beta*math.log(2))
    weight[ramp]=torch.exp(advantage[ramp]/beta[ramp])-1
    return weight


def hard_bc(actions,labels,mask):
    # Full demo denominator and action sum per S1; empty mask remains finite zero.
    return ((actions-labels).square().sum(-1)*mask.to(actions.dtype)).mean()


class DeterministicAgent(Agent):
    def __init__(self,config,method,device):
        super().__init__(config,method,device)
        n=self.p['network'];o=self.p['optimizer']
        self.actor=author.Actor(self.input_dim,self.action_dim,self.high,tuple(n['actor_hidden_dims'])).to(self.device)
        self.actor_target=copy.deepcopy(self.actor)
        self.optimizers['actor']=self.optimizer(self.actor.parameters(),'actor',o['actor_weight_decay'])
        self.critic=(author.VectorisedCritic(self.input_dim,self.action_dim,n['num_critics'],tuple(n['critic_hidden_dims']))
                     if method=='sprede' else TwinCritic(self.input_dim,self.action_dim,n['critic_hidden_dims'])).to(self.device)
        self.critic_target=copy.deepcopy(self.critic)
        self.optimizers['critic']=self.optimizer(self.critic.parameters(),'critic',o['critic_weight_decay'])

    def policy_action(self,x,stochastic=False):return self.actor(x)

    def target_values(self,batch):
        c=self.p['target']
        with torch.no_grad():
            noise=(torch.randn_like(batch['action'])*c['noise_std']).clamp(-c['noise_clip'],c['noise_clip'])
            next_action=(self.actor_target(batch['next_state'])+noise).clamp(self.low,self.high)
            q=self.critic_target(batch['next_state'],next_action)
            if self.method=='sprede':q=q[torch.randperm(q.shape[0])[:c['subset_size']]]
            target=batch['reward']+batch['mask']*c['gamma']*q.min(0).values
        return target

    def update(self,replay,demos,normalizer):
        for _ in range(self.p['schedule']['critic_rounds_per_trigger']):
            online,demo=self.draw(replay,demos,normalizer)
            target=self.target_values(online)
            current=self.critic(online['state'],online['action'])
            if self.method=='sprede':
                critic_loss=F.mse_loss(current,target.unsqueeze(0).expand_as(current))
            else:
                critic_loss=(current-target.unsqueeze(0)).square().mean(1).sum()
            if demo is not None:
                demo_target=self.target_values(demo)
                demo_q=self.critic(demo['state'],demo['action'])
                if self.method=='sprede':critic_loss=critic_loss+F.mse_loss(demo_q,demo_target.unsqueeze(0).expand_as(demo_q))
                else:critic_loss=critic_loss+(demo_q-demo_target.unsqueeze(0)).square().mean(1).sum()
            norm=gradient_step(critic_loss,[self.optimizers['critic']],self.critic.parameters())
            self.counters['critic_updates']+=1
            metrics={'critic_loss':critic_loss.item(),'critic_grad_norm':norm,**q_diagnostics(current,target)}
            if self.counters['critic_updates']%self.p['schedule']['actor_every_critic_rounds']==0:
                q=self.critic(online['state'],self.actor(online['state']))
                value=q.mean(0) if self.method=='sprede' else q[0]
                if self.method=='td3':actor_loss=-self.p['loss']['actor_scale']*value.mean()
                else:
                    predicted=self.actor(demo['state'])
                    if self.method=='qfilter':
                        with torch.no_grad():
                            mask=self.critic(demo['state'],demo['action'])[0]>self.critic(demo['state'],predicted)[0]
                        bc=hard_bc(predicted,demo['action'],mask)
                        metrics['accepted_demo_fraction']=mask.float().mean().item()
                    else:
                        policy_q=self.critic(demo['state'],predicted)
                        label_q=self.critic(demo['state'],demo['action'])
                        iqr=lambda v:torch.quantile(v,.75,dim=0,interpolation=self.p['loss']['quantile_interpolation'])-torch.quantile(v,.25,dim=0,interpolation=self.p['loss']['quantile_interpolation'])
                        beta=(iqr(policy_q)+iqr(label_q))/2*self.p['loss']['alpha']
                        weights=exponential_weight(label_q.mean(0)-policy_q.mean(0),beta)
                        bc=((predicted-demo['action']).square().mean(1)*weights).mean()
                        metrics.update(weight_mean=weights.detach().mean().item(),weight_zero_fraction=(weights==0).float().mean().item(),
                                       weight_one_fraction=(weights==1).float().mean().item(),beta_min=beta.detach().min().item(),
                                       beta_max=beta.detach().max().item(),
                                       beta_zero_count=(beta==0).sum().item())
                    actor_loss=-self.p['loss']['lambda1']*value.mean()+self.p['loss']['lambda2']*bc
                    metrics['bc_loss']=bc.detach().item()
                metrics['actor_grad_norm']=gradient_step(actor_loss,[self.optimizers['actor']],self.actor.parameters())
                metrics['actor_loss']=actor_loss.detach().item()
                self.counters['actor_updates']+=1
                polyak(self.critic,self.critic_target,self.p['target']['tau'])
                polyak(self.actor,self.actor_target,self.p['target']['tau'])
                self.counters['target_updates']+=1
            self.last_metrics.update(metrics)
        return self.last_metrics
