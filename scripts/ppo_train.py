# 解决 libiomp5md.dll 冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



import torch
import yaml

from rl.modules import ActorCritic
from rl.utils import RLLogger
from rl.envs import G1Env

def train():
    # 0、日志
    log_dir = "outputs/logs/ppo_train"
    logger = RLLogger()

    # 1、加载配置
    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        # print(config)

    
    # 2、初始化环境
    g1_env = G1Env("resources/unitree_g1/scene.xml")
    g1_env.reset()


    
    # 3、初始化智能体
    num_actor_obs = 1
    num_critic_obs = 1
    num_actions = 1
    
    ppo_agent = ActorCritic(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            config["policy"]["actor_hidden_dims"],
            config["policy"]["critic_hidden_dims"],
            config["policy"]["activation"],
            config["policy"]["init_noise_std"], 
            config["policy"]["noise_std_type"],
    )



    # 4、训练配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"当前训练使用的设备: {device}")

    # 5、开始训练

    obs, reward, done, info = g1_env.step()


if __name__ == "__main__":
    train()