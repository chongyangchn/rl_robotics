# ?? libiomp5md.dll ??
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import yaml
import time

from tqdm import tqdm
from datetime import datetime
from rl.algorithm import PPO, RunningMeanStd
from rl.modules import ActorCritic
from rl.storage import RolloutBuffer
from rl.utils import RLLogger
from rl.envs import G1Env


def train():
    start_time = time.time()

    run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = f"outputs/logs/ppo_train{run_name}"
    logger = RLLogger(log_dir)

    model_dir = f"outputs/logs/ppo_train{run_name}"
    os.makedirs(model_dir, exist_ok=True)

    with open("configs/g1.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    g1_env = G1Env("resources/unitree_g1/scene.xml")
    obs = g1_env.reset()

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
        lr=1e-4,
        entropy_coef=0.005, 
        value_loss_coef=0.5,
        update_epochs=3, 
        batch_size=256,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"using device: {device}")

    max_episodes = config['runner']['max_episodes']
    steps_per_episode = config['runner']['steps_per_episode']
    checkpoint_interval = config['runner']['checkpoint_interval']

    buffer = RolloutBuffer()
    global_step = 0

    for episode in tqdm(range(max_episodes), desc="Training:"):
        obs_raw = g1_env.reset()
        obs = obs_normalizer.normalize(obs_raw)
        obs_normalizer.update(obs_raw)

        episode_reward = 0
        done_count = 0
        episode_lengths_this_rollout = []
        steps_since_reset = 0

        for step in range(steps_per_episode):
            action, log_prob, value = ppo_agent.act(obs)
            next_obs_raw, reward, done, _ = g1_env.step(action)
            next_obs = obs_normalizer.normalize(next_obs_raw)
            obs_normalizer.update(next_obs_raw)

            buffer.store(obs, action, reward, done, log_prob, value)
            global_step += 1
            episode_reward += reward
            steps_since_reset += 1
            obs = next_obs

            if done:
                done_count += 1
                episode_lengths_this_rollout.append(steps_since_reset)
                steps_since_reset = 0

                obs_raw = g1_env.reset()
                obs = obs_normalizer.normalize(obs_raw)
                obs_normalizer.update(obs_raw)

        obs_tensor = torch.from_numpy(obs).float().to(device)
        with torch.no_grad():
            last_value = ppo_agent.model.evaluate(obs_tensor).cpu().item()
        loss_dict = ppo_agent.update(buffer, last_value=last_value)
        buffer.clear()

        done_rate = done_count / steps_per_episode
        avg_reward = episode_reward / steps_per_episode
        avg_episode_length = np.mean(episode_lengths_this_rollout) if episode_lengths_this_rollout else 0.0
        elapsed = time.time() - start_time
        fps = global_step / elapsed if elapsed > 0 else 0

        logger.add_scalar("Train/EpisodeAvgReward:", avg_reward, episode)
        logger.add_scalar("Train/ActorLoss:", loss_dict['actor_loss'], episode)
        logger.add_scalar("Train/CriticLoss:", loss_dict['critic_loss'], episode)
        logger.add_scalar("Train/DoneRate:", done_rate, episode)
        logger.add_scalar("Train/EpisodeLength:", avg_episode_length, episode)
        logger.add_scalar("Train/Entropy:", loss_dict['entropy'], episode)
        logger.add_scalar("Train/KLDivergence:", loss_dict['approx_kl'], episode)
        logger.add_scalar("Train/ExplainedVariance:", loss_dict['explained_variance'], episode)
        logger.add_scalar("Train/GradNorm:", loss_dict['grad_norm'], episode)
        logger.add_scalar("Train/LearningRate:", loss_dict['learning_rate'], episode)
        logger.add_scalar("Train/FPS:", fps, episode)

        if episode % checkpoint_interval == 0:
            logger.info(f"===== Episode {episode} =====")
            logger.info(
                f"Ep:{episode:6d} "
                f"Rew:{avg_reward:.3f} "
                f"EpLen:{avg_episode_length:.0f} "
                f"ActL:{loss_dict['actor_loss']:.4f} "
                f"CritL:{loss_dict['critic_loss']:.4f} "
                f"Ent:{loss_dict['entropy']:.3f} "
                f"KL:{loss_dict['approx_kl']:.5f} "
                f"EV:{loss_dict['explained_variance']:.3f} "
                f"GR:{loss_dict['grad_norm']:.3f} "
                f"DR:{done_rate:.2f} "
                f"FPS:{fps:.0f}"
            )
            save_dir = os.path.join(model_dir, f"ga_actor_{episode}.pth")
            torch.save({
                'episode': episode,
                'actor_state_dict': ppo_agent.model.actor.state_dict(),
                'critic_state_dict': ppo_agent.model.critic.state_dict(),
                'optimizer_state_dict': ppo_agent.optimizer.state_dict(),
                'normalizer': obs_normalizer.state_dict(),
                'config': config,
            }, save_dir)
            logger.info(f"model saved to {save_dir}")

    final_save_dir = os.path.join(model_dir, "g1_final_20260716.pth")
    torch.save({
        'episode': max_episodes,
        'actor_state_dict': ppo_agent.model.actor.state_dict(),
        'critic_state_dict': ppo_agent.model.critic.state_dict(),
        'optimizer_state_dict': ppo_agent.optimizer.state_dict(),
        'normalizer': obs_normalizer.state_dict(),
        'config': config,
    }, final_save_dir)

    logger.info(f"training complete, model saved to {final_save_dir}")
    end_time = time.time()
    print(f"Total time for {max_episodes} episodes: {(end_time - start_time) / 60:.2f}min")


if __name__ == "__main__":
    train()
