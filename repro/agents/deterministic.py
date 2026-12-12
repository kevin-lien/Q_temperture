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
        self.filter_activated_env_step=None
        self.live_labels=None  # Experiment 2 imitation arms: repro.execution.LabelBuffer
        # IBRL bootstrap (roadmap_ibrl_compare.md Part B): None, or set_bootstrap(...).
        self.bootstrap=None
        self.boot_teacher_rows=0
        self.boot_rows=0
        self.last_boot_fraction=0.0

    def set_bootstrap(self,rule,teacher,temperature=0.2,seed=0,cache=False):
        """rule 'hard': TD target uses argmax of min-twin target Q over {target actor, teacher};
        'soft': picks the teacher with probability sigmoid((Q_T - Q_RL) / temperature)."""
        if rule in (None,'none'):
            self.bootstrap=None
            return
        if rule not in ('hard','soft'):
            raise ValueError('bootstrap rule must be none, hard or soft')
        if self.method=='sprede':
            raise ValueError('IBRL bootstrap is defined for the twin-critic learners only')
        if not temperature>0:
            raise ValueError('bootstrap temperature must be positive')
        generator=torch.Generator(device=self.device)
        generator.manual_seed(20261212+int(seed)*7919)
        # cache=True: teacher answers come from Replay.boot_action/boot_valid, paid once per row through a
        # repro.teacher.BudgetedTeacher (roadmap_ibrl_compare_harder.md C3); rows without one use the TD3 target.
        self.bootstrap={'rule':rule,'teacher':teacher,'temperature':float(temperature),'generator':generator,
                        'cache':bool(cache)}

    def boot_metrics(self):
        if self.bootstrap is not None and self.bootstrap['cache']:
            cache=getattr(self,'boot_cache',None)
            return {'exec/boot_teacher_fraction_total':self.boot_teacher_rows/max(self.boot_rows,1),
                    'exec/teacher_boot_queries':float(cache.queries_paid if cache else 0),
                    'exec/boot_rows_answered':float(cache.rows_answered if cache else 0),
                    'exec/boot_rows_unanswered':float(cache.rows_unanswered if cache else 0)}
        return {'exec/boot_teacher_fraction_total':self.boot_teacher_rows/max(self.boot_rows,1),
                'exec/teacher_boot_queries':float(self.boot_rows)}

    def checkpoint_state(self):
        state=super().checkpoint_state()
        if self.method=='qfilter':
            state['filter_activated_env_step']=self.filter_activated_env_step
        return state

    def restore(self,state):
        super().restore(state)
        if self.method=='qfilter':
            self.filter_activated_env_step=state.get('filter_activated_env_step')

    def policy_action(self,x,stochastic=False):return self.actor(x)

    @torch.no_grad()
    def min_q(self,inputs,actions):
        """Pessimistic value min(Q_i) used by repro.execution; inputs are already normalised."""
        tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=self.device)
        return self.critic(tensor(inputs),tensor(actions)).min(0).values.cpu().numpy().astype('float64')

    def value(self,inputs):
        """V(x) = min(Q1,Q2)(x, pi(x)) without exploration noise (Experiment 3, AEG block advantage)."""
        tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=self.device)
        with torch.no_grad():
            x=tensor(inputs)
            return self.critic(x,self.actor(x)).min(0).values.cpu().numpy().astype('float64')

    def imitation_batch(self,demo,normalizer):
        """BC states/targets: the fixed demos, or live-teacher answers when a LabelBuffer is attached."""
        if self.live_labels is None:return demo['state'],demo['action']
        states,goals,actions=self.live_labels.sample(self.p['sampling']['demo'])
        tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=self.device)
        return tensor(normalizer.transform(states,goals)),tensor(actions)

    def target_values(self,batch):
        c=self.p['target']
        with torch.no_grad():
            noise=(torch.randn_like(batch['action'])*c['noise_std']).clamp(-c['noise_clip'],c['noise_clip'])
            next_action=(self.actor_target(batch['next_state'])+noise).clamp(self.low,self.high)
            q=self.critic_target(batch['next_state'],next_action)
            if self.method=='sprede':q=q[torch.randperm(q.shape[0])[:c['subset_size']]]
            q_next=q.min(0).values
            if self.bootstrap is not None:
                b=self.bootstrap
                q_teacher=self.critic_target(batch['next_state'],batch['teacher_next_action']).min(0).values
                if b['rule']=='hard':
                    use=q_teacher>q_next
                else:
                    prob=torch.sigmoid(((q_teacher-q_next)/b['temperature']).clamp(-50,50))
                    use=torch.rand(prob.shape,generator=b['generator'],device=prob.device)<prob
                if 'teacher_valid' in batch:
                    use=use&batch['teacher_valid']
                q_next=torch.where(use,q_teacher,q_next)
                n_use=int(use.sum().item())
                self.boot_teacher_rows+=n_use
                self.boot_rows+=int(use.numel())
                self.last_boot_fraction=n_use/max(int(use.numel()),1)
            target=batch['reward']+batch['mask']*c['gamma']*q_next
        return target

    def update(self,replay,demos,normalizer,train_env_steps=0):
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
            if self.bootstrap is not None:
                metrics['boot_teacher_fraction']=self.last_boot_fraction
            if self.counters['critic_updates']%self.p['schedule']['actor_every_critic_rounds']==0:
                q=self.critic(online['state'],self.actor(online['state']))
                value=q.mean(0) if self.method=='sprede' else q[0]
                if self.method=='td3':actor_loss=-self.p['loss']['actor_scale']*value.mean()
                elif self.method=='qfilter' and demo is None and (self.live_labels is None or not len(self.live_labels)):
                    # No BC targets: no fixed demos and no (recent) teacher labels yet.
                    if self.p['loss']['lambda2']!=0 and self.live_labels is None:
                        raise ValueError('Q-filter with lambda2 > 0 requires fixed demos or live_labels')
                    rl_term=-self.p['loss']['lambda1']*value.mean()
                    actor_loss=rl_term
                    actor_params=list(self.actor.parameters())
                    rl_grads=torch.autograd.grad(rl_term,actor_params,retain_graph=True)
                    metrics.update(
                        bc_loss=0.0,
                        actor_rl_loss=rl_term.detach().item(),
                        actor_bc_term=0.0,
                        actor_rl_grad_norm=torch.stack([g.detach().norm() for g in rl_grads]).norm().item(),
                        actor_bc_grad_norm=0.0,
                        effective_bc_lambda=0.0,
                    )
                else:
                    bc_state,bc_action=self.imitation_batch(demo,normalizer)
                    predicted=self.actor(bc_state)
                    if self.method=='qfilter':
                        filter_start=self.p['loss'].get('filter_start_env_steps',0)
                        filter_active=train_env_steps>=filter_start
                        if filter_active and self.filter_activated_env_step is None:
                            self.filter_activated_env_step=int(train_env_steps)
                        with torch.no_grad():
                            q_demo=self.critic(bc_state,bc_action)
                            q_policy=self.critic(bc_state,predicted)
                            # Fixed demos: Q1 (Experiment 1). Live labels: min(Q1,Q2), as in execution selection.
                            q_demo,q_policy=((q_demo[0],q_policy[0]) if self.live_labels is None
                                             else (q_demo.min(0).values,q_policy.min(0).values))
                            raw_mask=q_demo>q_policy
                            # Experiment 3 A5 (RecentLabels.q_filter = False) imitates every recent teacher step.
                            use_filter=filter_active and getattr(self.live_labels,'q_filter',True)
                            mask=raw_mask if use_filter else torch.ones_like(raw_mask)
                            q_gap=q_demo-q_policy
                        bc=hard_bc(predicted,bc_action,mask)
                        accepted=mask.float().mean().item()
                        metrics.update(
                            qfilter_active=float(filter_active),
                            qfilter_start_env_steps=float(filter_start),
                            accepted_demo_fraction=accepted,
                            q_gap_positive_fraction=raw_mask.float().mean().item(),
                            q_gap_mean=q_gap.mean().item(),
                            q_gap_std=q_gap.std(unbiased=False).item(),
                            q_gap_min=q_gap.min().item(),
                            q_gap_max=q_gap.max().item(),
                            effective_bc_lambda=self.p['loss']['lambda2']*accepted,
                        )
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
                    rl_term=-self.p['loss']['lambda1']*value.mean()
                    bc_term=self.p['loss']['lambda2']*bc
                    actor_loss=rl_term+bc_term
                    if self.method=='qfilter':
                        actor_params=list(self.actor.parameters())
                        rl_grads=torch.autograd.grad(rl_term,actor_params,retain_graph=True)
                        bc_grads=torch.autograd.grad(bc_term,actor_params,retain_graph=True)
                        metrics.update(
                            actor_rl_loss=rl_term.detach().item(),
                            actor_bc_term=bc_term.detach().item(),
                            actor_rl_grad_norm=torch.stack([g.detach().norm() for g in rl_grads]).norm().item(),
                            actor_bc_grad_norm=torch.stack([g.detach().norm() for g in bc_grads]).norm().item(),
                        )
                    metrics['bc_loss']=bc.detach().item()
                metrics['actor_grad_norm']=gradient_step(actor_loss,[self.optimizers['actor']],self.actor.parameters())
                metrics['actor_loss']=actor_loss.detach().item()
                self.counters['actor_updates']+=1
                polyak(self.critic,self.critic_target,self.p['target']['tau'])
                polyak(self.actor,self.actor_target,self.p['target']['tau'])
                self.counters['target_updates']+=1
            self.last_metrics.update(metrics)
        return self.last_metrics
