"""CPU MuJoCo subprocesses; explicit subset stepping, reset and simulator snapshots.

Workers use a dedicated pipe FD and never import torch or initialize CUDA.
There is no autoreset: the collector retains each true final observation for HER.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import traceback
from multiprocessing import Pipe
from multiprocessing.connection import Connection


def worker(fd):
    from repro.env import make_env,environment_state,restore_environment
    pipe=Connection(fd)
    env=None
    try:
        config,seed=pipe.recv()
        env=make_env(config)
        env.reset(seed=seed)  # Match the discarded seeded reset on each lane.
        env.action_space.seed(seed)
        pipe.send((True,{'pid':os.getpid(),'seed':seed,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}))
        while True:
            command,value=pipe.recv()
            if command=='close':break
            if command=='reset':result=env.reset()[0]
            elif command=='step':result=env.step(value)
            elif command=='sample':result=env.action_space.sample()
            elif command=='state':result=environment_state(env)
            elif command=='restore':restore_environment(env,value);result=None
            else:raise ValueError('Unknown environment worker operation')
            pipe.send((True,result))
    except (EOFError,BrokenPipeError):
        pass
    except BaseException:
        try:pipe.send((False,traceback.format_exc()))
        except (EOFError,BrokenPipeError):pass
    finally:
        if env is not None:env.close()
        pipe.close()


class SubprocessEnvironments:
    def __init__(self,config,seed,log_path):
        self.num_envs=config['environment']['num_envs']
        self.pipes=[];self.processes=[];self.worker_info=[]
        self.completed_step_calls=0
        log_path=Path(log_path);log_path.parent.mkdir(parents=True,exist_ok=True)
        child_env=os.environ.copy()
        child_env.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                         MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        try:
            with log_path.open('ab',buffering=0) as log:
                for i in range(self.num_envs):
                    parent,child=Pipe()
                    try:
                        process=subprocess.Popen([sys.executable,'-m','repro.vector_env','--worker-fd',str(child.fileno())],
                            pass_fds=(child.fileno(),),env=child_env,stdout=log,stderr=log)
                    finally:child.close()
                    self.pipes.append(parent);self.processes.append(process)
                    parent.send((config,seed+i*config['environment']['seed_stride']))
                self.worker_info=[self._receive(i) for i in range(self.num_envs)]
        except BaseException:
            self.close();raise

    def _receive(self,i):
        if not self.pipes[i].poll(120):
            raise RuntimeError('Environment worker {} timed out; see env-workers.log'.format(i))
        ok,value=self.pipes[i].recv()
        if not ok:raise RuntimeError('Environment worker {} failed:\n{}'.format(i,value))
        return value

    def request(self,indices,command,values=None):
        indices=list(indices)
        values=[None]*len(indices) if values is None else values
        if len(values)!=len(indices):raise ValueError('Worker argument count differs')
        for i,value in zip(indices,values):self.pipes[i].send((command,value))
        results=[]
        for i in indices:
            result=self._receive(i)
            if command=='step':self.completed_step_calls+=1
            results.append(result)
        return results

    def reset(self,indices):return self.request(indices,'reset')
    def step(self,indices,actions):return self.request(indices,'step',actions)
    def sample(self,indices):return self.request(indices,'sample')
    def state_dict(self):return self.request(range(self.num_envs),'state')
    def load_state_dict(self,states):
        if len(states)!=self.num_envs:raise ValueError('Number of checkpoint environments differs')
        self.request(range(self.num_envs),'restore',states)

    def close(self):
        for pipe,process in zip(self.pipes,self.processes):
            if process.poll() is None:
                try:pipe.send(('close',None))
                except (BrokenPipeError,EOFError,OSError):pass
        for pipe,process in zip(self.pipes,self.processes):
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
            pipe.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker-fd',type=int,required=True)
    worker(parser.parse_args().worker_fd)
