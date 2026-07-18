# 解决 libiomp5md.dll 冲突
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"



import torch
import yaml
import time

from tqdm import tqdm
from rl.algorithm import PPO, RunningMeanStd
from rl.modules import ActorCritic
from rl.storage import RolloutBuffer
from rl.utils import RLLogger
from rl.envs import G1Env

def train():
    start_time = time.time()

    # 0、基本参数路径设置
    # log路径
    log_dir = "outputs/logs/ppo_train"
    logger = RLLogger(log_dir)

    # 模型保存的路径
    model_dir = "outputs/logs/ppo_train"
    os.makedirs(model_dir, exist_ok=True)
    

    # 1、加载配置
    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
        # print(config)

    # 2、初始化环境
    g1_env = G1Env("resources/unitree_g1/scene.xml")
    obs = g1_env.reset()
    
    
    # 3、初始化智能体
    num_actor_obs = g1_env.obs_dim
    num_critic_obs = g1_env.obs_dim
    num_actions = g1_env.action_dim

    obs_normalizer = RunningMeanStd(shape=(num_actor_obs, ))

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

    for episode in tqdm(range(max_episodes), desc="Training:"):
        obs_raw = g1_env.reset()
        obs = obs_normalizer.normalize(obs_raw)
        obs_normalizer.update(obs_raw)

        # 初始化episode_reward
        episode_reward = 0
        done_count= 0

        for step in range(steps_per_episode):
            # 采集数据
            action, log_prob, value = ppo_agent.act(obs)
            next_obs_raw, reward, done, _ = g1_env.step(action)
            next_obs = obs_normalizer.normalize(next_obs_raw)
            obs_normalizer.update(next_obs_raw)

            # 存数据
            buffer.store(obs, action, reward, done, log_prob, value)
            episode_reward += reward
            obs = next_obs 

            if done:
                done_count += 1
                obs_raw = g1_env.reset()
                obs = obs_normalizer.normalize(obs_raw)
                obs_normalizer.update(obs_raw)
        

        # PPO更新
        obs_tensor = torch.from_numpy(obs).float().to(device)
        with torch.no_grad():
            last_value = ppo_agent.model.evaluate(obs_tensor).cpu().item()
        loss_dict = ppo_agent.update(buffer, last_value=last_value)

        # 缓存清理
        buffer.clear()

        done_rate = done_count / steps_per_episode
        avg_reward = episode_reward / steps_per_episode
        # tensorborad 输出
        logger.add_scalar("Train/EpisodeAvgReward:", avg_reward, episode)
        logger.add_scalar("Train/ActorLoss:", loss_dict['actor_loss'], episode)
        logger.add_scalar("Train/CriticLoss:", loss_dict['critic_loss'], episode)
        logger.add_scalar("Train/DoneRate:", done_rate, episode)

        # 日志记录
        if episode % checkpoint_interval == 0:
            # 输出中间信息            
            logger.info(f"#######################当前为第{episode}轮#######################")
            logger.info(
                f"Episode: {episode:4e} | "
                f"AvgReward: {avg_reward:.3f} | "
                f"ActorLoss: {loss_dict['actor_loss']:4f} | "
                f"CriticLoss: {loss_dict['critic_loss']:4f} | "
                f"DoneRate: {done_rate:.2f} | "
            )

            # 保存中间模型
            save_dir = os.path.join(model_dir, f"ga_actor_{episode}.pth")
            torch.save({
                'episode': episode,
                'actor_state_dict': ppo_agent.model.actor.state_dict(),
                'critic_state_dict': ppo_agent.model.critic.state_dict(),
                'optimizer_state_dict': ppo_agent.optimizer.state_dict(), 
                'normalizer': obs_normalizer.state_dict(),
                'config': config,
            }, save_dir)
            logger.info(f"当前为第{episode}轮, 中间模型已保存至{save_dir}")
    
    
    final_save_dir = os.path.join(model_dir, "g1_final_20260716.pth")
    torch.save({
        'episode': max_episodes,
        'actor_state_dict': ppo_agent.model.actor.state_dict(),
        'critic_state_dict': ppo_agent.model.critic.state_dict(),
        'optimizer_state_dict': ppo_agent.optimizer.state_dict(), 
        'normalizer': obs_normalizer.state_dict(),
        'config': config,
    }, final_save_dir)

    logger.info(f"训练完成！最终模型已保存至{final_save_dir}")
    end_time = time.time()
    print(f"Total time for {max_episodes} episodes: {(end_time - start_time) / 60}min")



if __name__ == "__main__":
    train()