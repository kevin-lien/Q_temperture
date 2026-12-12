"""FIFO ring storage, preserving logical sampling and per-method replacement."""
import hashlib
import random
import numpy as np


class Replay:
    def __init__(self, capacity, state_dim=25, action_dim=4, goal_dim=3):
        self.capacity = int(capacity)
        self.size = self.start = self.next_id = 0
        specs = {'state': (state_dim,np.float64), 'action':(action_dim,np.float64),
                 'reward':(0,np.float32), 'next_state':(state_dim,np.float64),
                 'goal':(goal_dim,np.float64), 'terminated':(0,np.bool_),
                 'truncated':(0,np.bool_), 'her':(0,np.bool_),
                 'episode':(0,np.int64), 'row_id':(0,np.int64)}
        self.arrays = {k:np.empty((self.capacity,n) if n else (self.capacity,),dtype=d)
                       for k,(n,d) in specs.items()}
        self.last_index = -1
        self.boot_cache = False

    def enable_boot_cache(self, action_dim):
        """IBRL with a teacher-query budget: one paid teacher answer at (next_state, goal) per row.
        Rows start invalid; repro.teacher.BootCache fills them right after insertion."""
        if self.size:
            raise ValueError('Enable the bootstrap cache before the first insert')
        self.arrays['boot_action'] = np.zeros((self.capacity, action_dim), dtype=np.float32)
        self.arrays['boot_valid'] = np.zeros((self.capacity,), dtype=np.bool_)
        self.boot_cache = True

    def recent_indices(self, count):
        """Storage indices of the last `count` inserted rows, oldest first (inserts are consecutive mod capacity)."""
        if count > min(self.size, self.capacity):
            raise ValueError('Fewer stored rows than requested')
        return (self.last_index - np.arange(count)[::-1]) % self.capacity

    def __len__(self):
        return self.size

    def add(self, state, action, reward, next_state, goal, terminated,
            truncated=False, her=False, episode=-1):
        if self.size < self.capacity:
            i = self.size
            self.size += 1
        else:
            i = self.start
            self.start = (self.start+1) % self.capacity
        values = [state,action,reward,next_state,goal,terminated,truncated,her,episode,self.next_id]
        for key,value in zip(self.arrays,values):
            self.arrays[key][i] = value
        if self.boot_cache:
            self.arrays['boot_valid'][i] = False
        self.last_index = i
        self.next_id += 1

    def sample(self, count, replacement):
        if not self.size or (not replacement and self.size < count):
            raise ValueError('Replay too small for configured sampling')
        logical = (np.random.randint(0,self.size,size=count) if replacement
                   else np.asarray(random.sample(range(self.size),count)))
        indices = (self.start+logical) % self.capacity
        return {key:value[indices].copy() for key,value in self.arrays.items()}

    def state_dict(self):
        return {'capacity':self.capacity,'size':self.size,'start':self.start,'next_id':self.next_id,
                'arrays':{k:v[:self.size].copy() for k,v in self.arrays.items()}}

    def load_state_dict(self, state):
        if state['capacity'] != self.capacity:
            raise ValueError('Replay capacity changed on resume')
        self.size,self.start,self.next_id = state['size'],state['start'],state['next_id']
        for k,v in state['arrays'].items():
            self.arrays[k][:self.size] = v
        self.last_index = (self.start+self.size-1) % self.capacity if self.size else -1

    def digest(self):
        h=hashlib.sha256()
        for k in sorted(self.arrays):
            h.update(self.arrays[k][:self.size].tobytes())
        h.update(str((self.size,self.start,self.next_id)).encode())
        return h.hexdigest()
