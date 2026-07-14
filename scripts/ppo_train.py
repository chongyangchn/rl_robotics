# 解决 libiomp5md.dll 冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



import torch
import yaml
import time

from rl.algorithm import PPO
from rl.modules import ActorCritic
from rl.storage import RolloutBuffer
from rl.utils import RLLogger
from rl.envs import G1Env

def train():
    start_time = time.time()

    # 0、基本参数路径设置

    log_dir = "outputs/logs/ppo_train"
    model_dir = "outputs/logs/ppo_train"
    os.makedirs(model_dir, exist_ok=True)


    logger = RLLogger(log_dir)

    # 1、加载配置
    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        # print(config)

    
    # 2、初始化环境
    g1_env = G1Env("resources/unitree_g1/scene.xml")
    g1_env.reset()

    
    # 3、初始化智能体
    num_actor_obs = g1_env.obs_dim
    num_critic_obs = g1_env.obs_dim
    num_actions = g1_env.action_dim

    ppo_agent = PPO(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            gamma=0.99,
            lam=0.95,
            clip_epsilon=0.2,
            lr=1e-3,
            entropy_coef=0.005,
            value_loss_coef=0.5,
            update_epochs=3,
            batch_size=256,
    )



    # 4、训练配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"当前训练使用的设备: {device}")

    # 5、run
    max_episodes = config['runner']['max_episodes']
    steps_per_episode = config['runner']['steps_per_episode']
    checkpoint_interval = config['runner']['checkpoint_interval']

    buffer = RolloutBuffer()

    for episode in range(max_episodes):
        obs = g1_env.reset()

        episode_reward = 0

        for step in range(steps_per_episode):
            # 采集数据
            action, log_prob, value = ppo_agent.act(obs)
            next_obs, reward, done, _ = g1_env.step(action)
            
            # 存数据
            buffer.store(obs, action, reward, done, log_prob, value)

            obs = next_obs 

            if done:
                obs = g1_env.reset()
        
        # PPO更新
        ppo_agent.update(buffer)

        # 缓存清理
        buffer.clear()

        # 日志记录
        if episode % checkpoint_interval == 0:
            save_dir = os.path.join(model_dir, f"ga_actor_{episode}.pth")
            torch.save({
                'episode': max_episodes,
                'actor_state_dict': ppo_agent.model.actor.state_dict(),
                'critic_state_dict': ppo_agent.model.critic.state_dict(),
                'optimizer_state_dict': ppo_agent.optimizer.state_dict(), 
                # 'normalizer': ppo_agent.model.actor.state_dict(),
                'config': config,
            }, save_dir)
            logger.info(f"当前为第{episode}轮, 中间模型已保存至{save_dir}")
    
    
    final_save_dir = os.path.join(model_dir, "g1_final_20260716.pth")
    torch.save({
        'episode': max_episodes,
        'actor_state_dict': ppo_agent.model.actor.state_dict(),
        'critic_state_dict': ppo_agent.model.critic.state_dict(),
        'optimizer_state_dict': ppo_agent.optimizer.state_dict(), 
        # 'normalizer': ppo_agent.model.actor.state_dict(),
        'config': config,
    }, final_save_dir)

    logger.info(f"训练完成！最终模型已保存至{final_save_dir}")
    end_time = time.time()
    print(f"Total time for {max_episodes} episodes: {(end_time - start_time) / 60}min")



if __name__ == "__main__":
    train()