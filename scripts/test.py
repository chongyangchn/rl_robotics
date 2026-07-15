# 解决 libiomp5md.dll 冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



import torch
import yaml
import time
import numpy as np
import mujoco
import mujoco.viewer

from rl.algorithm import PPO
from rl.modules import ActorCritic
from rl.storage import RolloutBuffer
from rl.utils import RLLogger
from rl.envs import G1Env


def test():
    print(3)

def G1_env_test():
    start_time = time.time()

    log_dir = "outputs/logs/ppo_train"
    model_dir = "outputs/logs/ppo_train"
    os.makedirs(model_dir, exist_ok=True)

    logger = RLLogger(log_dir)

    # 1、加载配置
    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    
    # 2、初始化环境
    g1_env = G1Env("resources/unitree_g1/scene.xml")
    obs = g1_env.reset()
    print(obs)
    print(f"length of obs is {len(obs)}\n")

    with mujoco.viewer.launch_passive(g1_env.model, g1_env.data) as viewer:
        for i in range(50):
            action = np.zeros(g1_env.action_dim)
            obs, reward, done, info = g1_env.step(action)
            viewer.sync()  

            if done:
                print(f"第 {i} 步摔倒")
                break

        # 重置，随机动作 100 步（看机器人晃动）
        obs = g1_env.reset()
        for i in range(100):
            action = np.random.uniform(-0.5, 0.5, size=g1_env.action_dim)
            obs, reward, done, info = g1_env.step(action)
            viewer.sync()
            if done:
                print(f"第 {i} 步摔倒")
                obs = g1_env.reset()



if __name__ == "__main__":
    # test()
    G1_env_test()