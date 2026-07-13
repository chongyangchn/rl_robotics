import torch
import torch.nn as nn
import torch.optim as optim

from rl.modules import ActorCritic
from rl.utils import RLLogger


class PPO:
    def __init__(self):
    

    # def act(self, actor_obs, critic_obs):

    # 1、收集数据
    # 2、计算GAE
    # 3、计算优势归一化
    # 4、PPO更新
    # 5、清空buffer
    # 6、日志保存 + checkpoint