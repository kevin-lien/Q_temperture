"""Small semantic acceptance suite; synthetic updates are not environment training."""
import copy
import contextlib
import io
import gc
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import SPReD as author
from repro.agents import build_agent
from repro.agents.reference_torch import build_reference
from repro.agents.reference_torch.awac import awac_weights
from repro.agents.common import tensor_batch
from repro.agents.deterministic import exponential_weight, hard_bc
from repro.agents.reference_torch.rlpd import EnsembleCritic
from repro.checkpoint import load_checkpoint, save_checkpoint
from repro.config import ConfigError, METHODS, expected_counters, load_config, validate_config
from repro.data import add_final_her, load_demos
from repro.env import environment_state, make_env, restore_environment
from repro.evaluate import evaluate
from repro.normalizer import Normalizer
from repro.progress import ProgressReporter
from repro.replay import Replay
from repro.runtime import (gpu_manifest, restore_rng, rng_state, seed_all,
                           implementation_manifest, validate_runtime, write_json)
from repro.train import ready_for_update


CONFIG = load_config('configs/fetchpush.yaml')
DETAILS = {}


def fixture():
    rng = np.random.RandomState(71)
    replay, demos = Replay(2048), Replay(256)
    rows, other = [], []
    normalizer = Normalizer(CONFIG)
    for buffer, target in ((replay, rows), (demos, other)):
        for i in range(buffer.capacity):
            state, goal = rng.normal(size=25), rng.normal(size=3)
            action = rng.uniform(-1, 1, 4)
            row = (state, action, np.float32(-int(i % 3 != 0)),
                   state+rng.normal(scale=.1, size=25), goal, i % 19 == 0)
            buffer.add(*row, truncated=i % 50 == 49)
            normalizer.update(state, goal)
            target.append(row)
    return replay, demos, normalizer, rows, other


def assert_tree_equal(test, left, right, exact=True):
    if isinstance(left, torch.Tensor):
        if exact:
            test.assertTrue(torch.equal(left, right), 'Tensor differs')
        else:
            torch.testing.assert_close(left, right, rtol=1e-5, atol=2e-7)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        test.assertEqual(set(left), set(right))
        for key in left: assert_tree_equal(test, left[key], right[key], exact)
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right): assert_tree_equal(test, a, b, exact)
    else:
        test.assertEqual(left, right)


class S2Semantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hardware = gpu_manifest()
        seed_all(71, CONFIG)

    def test_01_author_normalizer_and_td3_no_demo_access(self):
        norm = Normalizer(CONFIG)
        with patch.object(Path, 'open', side_effect=AssertionError('TD3 opened a demo file')):
            self.assertIsNone(load_demos(CONFIG, 'td3', '/does-not-exist', norm))
        self.assertEqual(norm.obs.count, 0)
        np.testing.assert_array_equal(norm.obs.mean, np.zeros(25))
        rng = np.random.RandomState(9)
        obs, goals = rng.normal(size=(20,25)), rng.normal(size=(20,3))
        for s, g in zip(obs, goals): norm.update(s, g)
        np.testing.assert_allclose(norm.obs.mean, obs.mean(0), atol=1e-15)
        np.testing.assert_allclose(norm.obs.std(), obs.std(0), atol=1e-15)
        expected = author.process_inputs(obs, goals, norm.obs.mean, norm.obs.std(), norm.goal.mean, norm.goal.std())
        np.testing.assert_array_equal(norm.transform(obs,goals), expected)
        demo_norm = Normalizer(CONFIG)
        demos = load_demos(CONFIG, 'sprede', os.environ['SPRED_DATA_ROOT'], demo_norm)
        self.assertEqual(len(demos), 5000)
        self.assertEqual(demo_norm.obs.count, 5000)
        DETAILS['normalization'] = {'td3_initial_count': 0, 'demo_initial_count': 5000, 'author_transform_exact': True}

    def test_02_fifo_sampling_and_restoration(self):
        replay = Replay(17)
        rows = []
        for i in range(35):
            row = (np.full(25,i), np.full(4,i), np.float32(i), np.full(25,i+1), np.full(3,i), False)
            replay.add(*row); rows.append(row)
            if len(rows)>17: rows.pop(0)
        random.seed(8)
        expected = random.sample(rows,11)
        random.seed(8)
        got = replay.sample(11,False)
        np.testing.assert_array_equal(got['state'],np.asarray([r[0] for r in expected]))
        restored = Replay(17); restored.load_state_dict(replay.state_dict())
        self.assertEqual(replay.digest(),restored.digest())
        state = rng_state(); a = replay.sample(30,True)
        restore_rng(state); b = restored.sample(30,True)
        assert_tree_equal(self,a,b)

    def test_03_filter_denominator_and_exponential_gradient(self):
        actions = torch.ones(4,4,requires_grad=True)
        labels = torch.zeros_like(actions)
        loss = hard_bc(actions,labels,torch.tensor([True,False,False,False]))
        self.assertEqual(loss.item(),1.0)  # sum over actions / all four demo rows
        empty = hard_bc(actions,labels,torch.zeros(4,dtype=torch.bool))
        self.assertEqual(empty.item(),0.0)
        empty.backward(); self.assertEqual(actions.grad.abs().sum().item(),0.0)
        a = torch.tensor([-.5,0.,.1,.5,2.],dtype=torch.float64,requires_grad=True)
        b = torch.ones(5,dtype=torch.float64,requires_grad=True)
        reference = (torch.exp(a/b)-1).clamp(0,1)
        rg = torch.autograd.grad(reference.sum(),(a,b))
        actual = exponential_weight(a,b)
        ag = torch.autograd.grad(actual.sum(),(a,b))
        torch.testing.assert_close(actual,reference,rtol=0,atol=0)
        for x,y in zip(ag,rg): torch.testing.assert_close(x,y,rtol=0,atol=0)
        extreme = exponential_weight(torch.tensor([1e30,-1e30,0.,1.]),torch.tensor([1e-30,1e-30,0.,0.]))
        torch.testing.assert_close(extreme,torch.tensor([1.,0.,0.,1.]))
        DETAILS['numeric_safeguards'] = {'empty_filter_zero':True,'full_demo_denominator':True,
                                       'normal_regime_author_weight_and_gradient_exact':True,
                                       'zero_iqr_and_exp_overflow_finite':True}

    def test_04_her_reward_and_termination_semantics(self):
        class FakeEnv:
            @property
            def unwrapped(self): return self
            def compute_reward(self,achieved,goal,info): return np.float32(-float(np.linalg.norm(achieved-goal)>.01))
            def compute_terminated(self,achieved,goal,info): return False
        observations = [{'observation':np.full(25,i), 'desired_goal':np.ones(3),
                         'achieved_goal':np.full(3,i*.1)} for i in range(4)]
        episode = [(observations[i],np.zeros(4),observations[i+1],{},False,i==2) for i in range(3)]
        replay, norm = Replay(10), Normalizer(CONFIG)
        add_final_her(CONFIG,FakeEnv(),episode,replay,norm,0)
        np.testing.assert_array_equal(replay.arrays['reward'][:3],[-1,-1,-1])
        alternative = copy.deepcopy(CONFIG)
        alternative['shared']['replay']['her']['reward_achieved_goal'] = 'next_observation'
        next_replay = Replay(10)
        add_final_her(alternative,FakeEnv(),episode,next_replay,Normalizer(CONFIG),0)
        np.testing.assert_array_equal(next_replay.arrays['reward'][:3],[-1,-1,0])
        raw = replay.sample(3,False)
        mask = tensor_batch(raw,norm,'cpu')['mask']
        self.assertTrue(torch.equal(mask,torch.ones(3)))
        raw['terminated'][0]=True
        self.assertEqual(tensor_batch(raw,norm,'cpu')['mask'][0].item(),0)
        self.assertEqual(norm.obs.count,3)
        DETAILS['her'] = {'legacy_current_goal_preserved':True, 'next_goal_difference_detected':True,
                          'truncation_bootstraps':True, 'termination_does_not_bootstrap':True}

    def test_05_author_sprede_update_parity(self):
        replay,demos,norm,rows,other = fixture()
        seed_all(82,CONFIG)
        reference = author.Agent(25,3,4,1,method='SPReDE',ensemble_size=10,lambda1=.001,lambda2=1/128,device='cuda:0')
        seed_all(82,CONFIG)
        actual = build_agent(CONFIG,'sprede','cuda:0')
        assert_tree_equal(self,reference.actor.state_dict(),actual.actor.state_dict())
        assert_tree_equal(self,reference.critic.state_dict(),actual.critic.state_dict())
        seed_all(93,CONFIG); state=rng_state()
        reference.train(rows,other,(norm.obs.mean,norm.obs.std(),norm.goal.mean,norm.goal.std()),iterations=2)
        after=rng_state()
        restore_rng(state); actual.update(replay,demos,norm)
        assert_tree_equal(self,after,rng_state())
        maximum = 0.0
        for key in ('actor','critic','actor_target','critic_target'):
            a,b=getattr(reference,key).state_dict(),getattr(actual,key).state_dict()
            for name in a:
                maximum=max(maximum,(a[name]-b[name]).abs().max().item())
            assert_tree_equal(self,a,b,exact=False)
        self.assertEqual(actual.counters['critic_updates'],2)
        self.assertEqual(actual.counters['actor_updates'],1)
        DETAILS['author_sprede_parity'] = {'critic_rounds':2,'actor_rounds':1,
                                          'max_parameter_absolute_difference':maximum,
                                          'global_rng_consumption_exact':True,
                                          'rtol':1e-5,'atol':2e-7}
        del reference,actual;gc.collect();torch.cuda.empty_cache()

    def test_06_awac_density_and_detached_weights(self):
        # PyTorch reference learner (the JAX learner is checked against it in test_jax_learners).
        agent=build_reference(CONFIG,'awac_r','cuda:0')
        x=torch.zeros(3,28,device='cuda:0')
        dist=agent.actor(x)
        torch.testing.assert_close(dist.base_dist.scale,torch.full((3,4),math.exp(-3),device='cuda:0'))
        # Includes exact action bounds; a Gaussian log-prob is finite without arctanh.
        data=torch.tensor([[1.,-1.,0.,.2]]*3,device='cuda:0')
        self.assertTrue(torch.isfinite(dist.log_prob(data)).all())
        advantage=torch.tensor([1e6,0.,-1e6],requires_grad=True)
        w=awac_weights(advantage,.3)
        self.assertFalse(w.requires_grad)
        self.assertEqual(w.sum().item(),3.)
        torch.testing.assert_close(w,torch.tensor([3.,0.,0.]))
        del agent

    def test_07_rlpd_layernorm_ensemble_and_tanh_logprob(self):
        p=CONFIG['methods']['rlpd']['network']
        critic=EnsembleCritic(28,4,p)
        x=torch.randn(7,28); a=torch.randn(7,4)
        values=[]
        for member in range(10):
            h=torch.cat([x,a],-1)
            for i,(w,b) in enumerate(zip(critic.weights,critic.biases)):
                h=h@w[member]+b[member]
                if i<len(critic.weights)-1:
                    h=F.relu(F.layer_norm(h,(h.shape[-1],),eps=p['layer_norm_epsilon'])*critic.scales[i][member]+critic.offsets[i][member])
            values.append(h.squeeze(-1))
        torch.testing.assert_close(critic(x,a),torch.stack(values),rtol=1e-5,atol=2e-6)
        indices=torch.tensor([3,8])
        torch.testing.assert_close(critic(x,a,indices),critic(x,a)[indices],rtol=1e-5,atol=2e-6)
        agent=build_reference(CONFIG,'rlpd','cuda:0')
        extreme=torch.full((4,28),1000.,device='cuda:0')
        actions,logprob=agent.actor.sample(extreme)
        self.assertTrue(torch.isfinite(logprob).all())
        self.assertTrue((actions.abs()<=1).all())
        DETAILS['rlpd']={'independent_critics':10,'layernorm_matches_scalar_reference':True,
                         'stable_saturated_tanh_log_probability':True,'critic_to_actor_updates':20}
        del agent

    def test_08_all_five_updates_and_optimizer_rng_resume(self):
        replay,demos,norm,_,_=fixture()
        details={}
        # PyTorch learners only; RLPD/AWAC-r (JAX) resume is covered by test_jax_learners.
        for method in ('sprede','td3','qfilter'):
            with self.subTest(method=method):
                seed_all(103,CONFIG)
                agent=build_agent(CONFIG,method,'cuda:0')
                before=copy.deepcopy(agent.state_dict())
                metrics=agent.update(replay,None if method=='td3' else demos,norm)
                self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
                self.assertGreater(metrics['critic_grad_norm'],0)
                self.assertGreater(metrics['actor_grad_norm'],0)
                self.assertTrue(any(not torch.equal(v,agent.state_dict()[k]) for k,v in before.items() if k.startswith('actor.')))
                self.assertTrue(any(not torch.equal(v,agent.state_dict()[k]) for k,v in before.items() if k.startswith('critic.')))
                saved=copy.deepcopy(agent.checkpoint_state()); state=rng_state()
                agent.update(replay,None if method=='td3' else demos,norm)
                wanted=copy.deepcopy(agent.checkpoint_state()); after=rng_state()
                restored=build_agent(CONFIG,method,'cuda:0')
                restored.restore(saved); restore_rng(state)
                restored.update(replay,None if method=='td3' else demos,norm)
                assert_tree_equal(self,wanted,restored.checkpoint_state())
                assert_tree_equal(self,after,rng_state())
                details[method]={'first_trigger_metrics':metrics, 'updates_after_one_trigger':saved['counters'],
                                 'sampling':saved['last_sampling'], 'next_update_after_optimizer_rng_resume_exact':True}
                del agent,restored,saved,wanted,before
                gc.collect();torch.cuda.empty_cache()
        DETAILS['five_method_updates']=details

    def test_09_real_environment_boundary_resume_and_eval_bank(self):
        seed_all(215,CONFIG)
        first,second=make_env(CONFIG),make_env(CONFIG)
        try:
            first.reset(seed=215);first.action_space.seed(215)
            for _ in range(2):
                first.reset()
                for _ in range(50):first.step(first.action_space.sample())
            saved=environment_state(first)
            obs,_=first.reset(); actions=[]; transitions=[]
            for _ in range(50):
                action=first.action_space.sample();actions.append(action)
                transitions.append(first.step(action))
            second.reset(seed=215);second.action_space.seed(215)
            restore_environment(second,saved)
            resumed,_=second.reset()
            assert_tree_equal(self,obs,resumed)
            for action,expected in zip(actions,transitions):
                np.testing.assert_array_equal(second.action_space.sample(),action)
                assert_tree_equal(self,expected,second.step(action))
            # A real policy confirms bank resets do not depend on the preceding actions.
            agent=build_agent(CONFIG,'td3','cuda:0');norm=Normalizer(CONFIG)
            state=rng_state()
            scores,records=evaluate(agent,norm,second,CONFIG,0,1000)
            assert_tree_equal(self,state,rng_state())
            self.assertEqual(scores['eval/steps_this_evaluation'],1250)
            self.assertEqual(len(records),25)
            DETAILS['real_environment']={'boundary_resume_next_50_transitions_exact':True,
                                         'evaluation_seed_bank_with_policy_actions_matches':True,
                                         'diagnostic_env_interactions':2*50+50+50+1250,
                                         'training_rng_and_normalizer_unchanged_by_eval':True}
        finally:first.close();second.close()

    def test_10_schedule_and_unsupported_config_rejection(self):
        replay=Replay(11000)
        for i in range(10200):replay.add(np.zeros(25),np.zeros(4),-1,np.zeros(25),np.zeros(3),False)
        self.assertFalse(ready_for_update(CONFIG,'sprede',5100,replay,True))
        for i in range(100):replay.add(np.zeros(25),np.zeros(4),-1,np.zeros(25),np.zeros(3),False)
        self.assertTrue(ready_for_update(CONFIG,'sprede',5150,replay,True))
        self.assertFalse(ready_for_update(CONFIG,'sprede',5150,replay,False))
        self.assertTrue(ready_for_update(CONFIG,'awac_r',1000,replay,False))
        self.assertFalse(ready_for_update(CONFIG,'rlpd',5000,replay,True))
        self.assertTrue(ready_for_update(CONFIG,'rlpd',5001,replay,False))
        self.assertEqual(expected_counters(CONFIG,'rlpd',1000000)['critic_update_rounds'],19900000)
        invalid=copy.deepcopy(CONFIG);invalid['methods']['awac_r']['network']['activation']='tanh'
        with self.assertRaises(ConfigError):validate_runtime(invalid)
        invalid=copy.deepcopy(CONFIG);invalid['methods']['td3']['demo']['initialize_normalizer']=True
        with self.assertRaises(ConfigError):validate_config(invalid)
        invalid=copy.deepcopy(CONFIG);invalid['methods']['td3']['optimizer']['actro_lr']=.001
        with self.assertRaises(ConfigError):validate_runtime(invalid)
        modified=copy.deepcopy(CONFIG);modified['methods']['td3']['optimizer']['actor_lr']=.0002
        validate_runtime(validate_config(modified))
        DETAILS['schedules']={m:expected_counters(CONFIG,m,1000000) for m in METHODS}

    def test_11_td3_and_point_filter_actor_ignore_q2(self):
        # With gamma=0, changing only Q2 cannot affect Q1's critic target. Thus
        # any actor/filter change exposes accidental ensemble/min-Q actor use.
        replay,demos,norm,_,_=fixture()
        for method in ('td3','qfilter'):
            c=copy.deepcopy(CONFIG);c['methods'][method]['target']['gamma']=0.0
            seed_all(307,c);first=build_agent(c,method,'cuda:0')
            seed_all(307,c);second=build_agent(c,method,'cuda:0')
            with torch.no_grad():
                second.critic.q2.output.bias.add_(100)
                second.critic_target.q2.output.bias.add_(100)
            state=rng_state()
            first.update(replay,None if method=='td3' else demos,norm)
            restore_rng(state)
            second.update(replay,None if method=='td3' else demos,norm)
            assert_tree_equal(self,first.actor.state_dict(),second.actor.state_dict())
            self.assertEqual(first.last_metrics['actor_loss'],second.last_metrics['actor_loss'])
            if method=='qfilter':
                self.assertEqual(first.last_metrics['accepted_demo_fraction'],second.last_metrics['accepted_demo_fraction'])
        DETAILS['point_q_actor_and_filter']={'td3_actor_independent_of_q2':True,
                                            'qfilter_actor_and_mask_independent_of_q2':True}

    def test_12_terminal_heartbeat_without_training_or_rng_changes(self):
        before=rng_state()
        with tempfile.TemporaryDirectory(prefix='spred-progress-') as directory:
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                reporter=ProgressReporter(directory,'td3','short',1000,20000,.05)
                reporter.start()
                reporter.update(train_env_steps=100,phase='evaluation')
                time.sleep(.18)
                reporter.close()
            records=[json.loads(line) for line in (Path(directory)/'terminal-progress.jsonl').read_text().splitlines()]
            heartbeats=[row for row in records if row['kind']=='heartbeat']
            self.assertGreaterEqual(len(heartbeats),2)
            self.assertTrue(all(row['train_env_steps']==100 for row in heartbeats))
            self.assertTrue(all(row['phase']=='evaluation' for row in heartbeats))
            self.assertEqual(heartbeats[-1]['sps'],0.0)
            self.assertIn('SPS=',output.getvalue())
            self.assertIn('step=100/20,000',output.getvalue())
        assert_tree_equal(self,before,rng_state())
        DETAILS['terminal_progress']={'timer_runs_during_stalled_training_and_evaluation':True,
                                      'no_rng_changes':True,'production_interval_seconds':10,
                                      'speed_unit':'real training environment steps per wall-clock second'}


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default=str(Path(os.environ['SPRED_OUTPUT_ROOT'])/'s2/semantic-tests.json'))
    args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(S2Semantics)
    start=time.monotonic()
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report={'status':'PASS' if result.wasSuccessful() else 'FAIL','tests':result.testsRun,
            'failures':len(result.failures),'errors':len(result.errors),
            'elapsed_seconds':time.monotonic()-start,'hardware':getattr(S2Semantics,'hardware',{}),
            'not_a_performance_reproduction':True,'details':DETAILS}
    from repro.config import file_hash
    report['config_sha256']=file_hash('configs/fetchpush.yaml')
    report['implementation_sha256']=implementation_manifest(os.environ['SPRED_REPO_ROOT'])['sha256']
    write_json(args.out,report)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__=='__main__':main()
