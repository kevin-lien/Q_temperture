"""Necessary parallel collector semantics. CPU only; no training GPU allocation."""
import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from repro.agents import build_agent
from repro.config import METHODS,expected_counters,load_config
from repro.data import add_final_her
from repro.env import make_env
from repro.normalizer import Normalizer
from repro.parallel_train import catch_up_updates,next_batch_size
from repro.parallel_train import run as parallel_run
from repro.checkpoint import load_checkpoint
from repro.progress import ProgressReporter
from repro.replay import Replay
from repro.runtime import validate_runtime
from repro.runtime import append_json
from repro.test_s2 import assert_tree_equal
from repro.vector_env import SubprocessEnvironments


class ParallelSemantics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config=validate_runtime(load_config('configs/fetchpush.yaml'))
        cls.temp=tempfile.TemporaryDirectory()
        cls.pool=SubprocessEnvironments(cls.config,71,Path(cls.temp.name)/'workers.log')
        cls.env=make_env(cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.pool.close();cls.env.close();cls.temp.cleanup()

    def test_01_cpu_workers_and_serial_lane0(self):
        self.assertEqual(len({x['pid'] for x in self.pool.worker_info}),32)
        self.assertTrue(all(x['cuda_visible_devices']=='' for x in self.pool.worker_info))
        # Restore the exact lane0 state into an independent serial env.
        from repro.env import restore_environment
        self.pool.reset(range(32));state=self.pool.state_dict()[0]
        restore_environment(self.env,state)
        action=np.array([.1,-.2,.3,0.])
        assert_tree_equal(self,self.pool.step([0],[action])[0],self.env.step(action))

    def test_02_partial_simulator_and_action_rng_restore(self):
        self.pool.reset(range(32))
        for _ in range(7):self.pool.step(range(32),np.zeros((32,4)))
        states=self.pool.state_dict()
        actions=self.pool.sample(range(32));a=self.pool.step(range(32),actions)
        self.pool.load_state_dict(states)
        other=self.pool.sample(range(32));b=self.pool.step(range(32),other)
        assert_tree_equal(self,actions,other);assert_tree_equal(self,a,b)

    def test_03_lane_local_her_and_real_step_count(self):
        n=32;observations=self.pool.reset(range(n));buffers=[[] for _ in range(n)]
        replay=Replay(4000);normalizer=Normalizer(self.config)
        before=self.pool.completed_step_calls
        for t in range(50):
            actions=np.zeros((n,4));results=self.pool.step(range(n),actions)
            for i,(nxt,reward,terminated,truncated,info) in enumerate(results):
                obs=observations[i]
                self.assertFalse(terminated);self.assertEqual(truncated,t==49)
                replay.add(obs['observation'],actions[i],reward,nxt['observation'],obs['desired_goal'],terminated,
                           truncated=truncated,episode=i)
                buffers[i].append((obs,actions[i].copy(),nxt,info,terminated,truncated));observations[i]=nxt
        for i in range(n):add_final_her(self.config,self.env,buffers[i],replay,normalizer,i)
        self.assertEqual(self.pool.completed_step_calls-before,1600)
        self.assertEqual(replay.next_id,3200)
        self.assertEqual(np.count_nonzero(replay.arrays['her'][:3200]),1600)
        for i in range(n):
            selected=replay.arrays['her'][:3200] & (replay.arrays['episode'][:3200]==i)
            goal=np.repeat(observations[i]['achieved_goal'][None,:],50,axis=0)
            np.testing.assert_array_equal(replay.arrays['goal'][:3200][selected],goal)
        # No autoreset: final observation remains the lane's final state.
        self.assertTrue(all(s['wrappers'][0]['_elapsed_steps']==50 for s in self.pool.state_dict()))

    def test_04_batch_actions_for_all_five_methods(self):
        torch.manual_seed(9);inputs=np.random.RandomState(8).normal(size=(32,28))
        for method in METHODS:
            agent=build_agent(self.config,method,'cpu')
            batched=agent.act_batch(inputs)
            serial=np.stack([agent.act(row) for row in inputs])
            np.testing.assert_allclose(batched,serial,rtol=1e-5,atol=2e-6)
            self.assertEqual(batched.shape,(32,4))
            if method in ('awac_r','rlpd'):
                self.assertTrue(np.isfinite(agent.act_batch(inputs,stochastic=True)).all())

    def test_05_optimizer_budget_not_divided_by_num_envs(self):
        class CountingAgent:
            def __init__(self,p):self.p=p;self.counters={'critic_updates':0};self.calls=0
            def update(self,*unused):
                self.counters['critic_updates']+=self.p['schedule']['critic_rounds_per_trigger'];self.calls+=1
        for method in METHODS:
            agent=CountingAgent(self.config['methods'][method])
            for step in range(1,20001):catch_up_updates(self.config,method,step,agent,None,None,None)
            self.assertEqual(agent.counters['critic_updates'],expected_counters(self.config,method,20000)['critic_update_rounds'])
        self.assertEqual(expected_counters(self.config,'rlpd',5032)['critic_update_rounds'],640)

    def test_06_exact_budget_evaluation_and_warmup_boundaries(self):
        for method in METHODS:
            step=cursor=0;seen=[]
            while step<20000:
                count=next_batch_size(step,20000,32,cursor,self.config,method)
                self.assertTrue(0<count<=32)
                step+=count;cursor=(cursor+count)%32;seen.append(step)
            self.assertEqual(step,20000)
            self.assertTrue(set((5000,10000,15000,20000))<=set(seen))
            self.assertIn(expected_counters(self.config,method,20000)['first_update_env_step'],seen)

    def test_07_terminal_omits_update_counters(self):
        reporter=ProgressReporter(Path(self.temp.name),'td3','short',1000,20000,10)
        reporter.update(critic_updates=100,actor_updates=50,critic_loss=.25)
        output=io.StringIO()
        with contextlib.redirect_stdout(output):reporter._emit('test')
        self.assertNotIn('critic=',output.getvalue());self.assertNotIn('actor=',output.getvalue())
        self.assertIn('avg_SPS=',output.getvalue());self.assertIn('loss=0.25',output.getvalue())

    @unittest.skipUnless(os.environ.get('SPRED_RUN_CPU_INTEGRATION')=='1',
                         'Full CPU runner check is opt-in; user runs training benchmarks themselves')
    def test_08_full_runner_partial_episode_optimizer_resume(self):
        # Explicit CPU unit-test double for tracking only. Production always uses W&B online.
        class TestLogger:
            def __init__(self,directory,config,method,stage,seed,metadata,resume_id=None,event=0):
                self.directory=Path(directory);self.event=event;self.run=self
                self.id='cpu-semantic-test';self.url='cpu-semantic-test'
            def log(self,values):
                append_json(self.directory/'metrics.jsonl',{'event':self.event,**values});self.event+=1
            def publish(self,*unused):pass
            def finish(self,*unused,**kw):pass
        config=copy.deepcopy(self.config);config['stages']['interface']['max_env_steps']=10500
        root=Path(self.temp.name)/'runner';root.mkdir()
        config_path=root/'config.yaml';config_path.write_text(yaml.safe_dump(config))
        with patch('repro.parallel_train.gpu_manifest',return_value={'cpu_semantic_test_only':True,'physical_gpu_uuid':'cpu-test-no-cuda'}), \
             patch('repro.parallel_train.RunLogger',TestLogger),patch.dict('os.environ',{'SPRED_DEVICE':'cpu'}):
            parallel_run(config,config_path,'td3','interface',1000,root/'full')
            parallel_run(config,config_path,'td3','interface',1000,root/'split',stop_after=10000)
            pause=load_checkpoint(root/'split/checkpoints/latest.pt')
            self.assertGreater(sum(map(len,pause['collector']['episode_buffers'])),0)
            self.assertGreater(pause['agent']['counters']['critic_updates'],0)
            parallel_run(config,config_path,'td3','interface',1000,root/'split',resume=root/'split/checkpoints/latest.pt')
        a=load_checkpoint(root/'full/checkpoints/final.pt');b=load_checkpoint(root/'split/checkpoints/final.pt')
        for key in ('agent','normalizer','replay','rng','environments','evaluation_environment','collector'):
            assert_tree_equal(self,a[key],b[key])
        self.assertEqual(a['train_env_steps'],10500)
        result=json.loads((root/'split/run.json').read_text())
        self.assertEqual(result['physical_training_interactions'],10500)
        self.assertEqual(result['counters']['critic_updates'],expected_counters(config,'td3',10500)['critic_update_rounds'])


if __name__=='__main__':unittest.main(verbosity=2)
