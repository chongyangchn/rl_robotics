import torch
import numpy as np

class RolloutBuffer:
    """预分配固定大小 numpy 数组，避免每轮 np.stack 的开销"""
    def __init__(self):
        self.states = None
        self.actions = None
        self.rewards = None
        self.dones = None
        self.log_probs = None
        self.values = None
        self.returns = None
        self.advantages = None
        self._pos = 0
        self._size = 0
    
    # 存数据
    def allocate(self, buffer_size, obs_dim, action_dim):
        """在训练前预分配内存（在 ppo_train.py 里调用一次）"""
        self.states = np.zeros((buffer_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(buffer_size, dtype=np.float32)
        self.dones = np.zeros(buffer_size, dtype=bool)
        self.log_probs = np.zeros(buffer_size, dtype=np.float32)
        self.values = np.zeros(buffer_size, dtype=np.float32)
        self._pos = 0
        self._size = buffer_size

    def store(self, state, action, reward, done, log_prob, value):
        idx = self._pos
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.dones[idx] = done
        self.log_probs[idx] = log_prob
        self.values[idx] = value
        self._pos += 1


    # def fnish_path(self, last_value=0.0):
    #     n = len(self.rewards)
    
    # 数据清零
    def clear(self):
        self._pos = 0