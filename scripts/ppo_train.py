# 解决 libiomp5md.dll 冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



import torch
import yaml

from rl.modules import ActorCritic
from rl.utils import RLLogger

def train():
    # 0、日志
    log_dir = "outputs/logs/ppo_train"
    logger = RLLogger()

    # 1、加载配置
    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        # print(config)

    
    # 2、初始化环境

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"当前训练使用的设备: {device}")


    # 3、初始化智能体




    # 4、训练配置

    # 5、开始训练

if __name__ == "__main__":
    train()