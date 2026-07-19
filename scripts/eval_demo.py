"""演示训练好的走路模型"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
import mujoco
import mujoco.viewer
import time

from rl.envs import G1Env
from rl.modules import ActorCritic
from rl.algorithm import RunningMeanStd


def eval_demo():
    # 最新训练好的模型
    ckpt_path = "outputs/logs/ppo_train20260718_173146/ga_actor_5700.pth"

    # 1. 创建环境
    env = G1Env("resources/unitree_g1/scene.xml")
    obs_dim = env.obs_dim
    action_dim = env.action_dim

    # 2. 加载 checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    print(f"加载第 {ckpt['episode']} 轮的模型")

    # 3. 创建模型并加载 actor 权重
    model = ActorCritic(
        obs_dim, obs_dim, action_dim,
        actor_hidden_dims=[256, 256, 256],
        critic_hidden_dims=[256, 256, 256],
        activation="elu",
        init_noise_std=0.3,
        noise_std_type="scalar",
    ).to(device)
    model.actor.load_state_dict(ckpt["actor_state_dict"])
    model.eval()

    # 4. 加载 normalizer
    obs_normalizer = RunningMeanStd(shape=(obs_dim,))
    obs_normalizer.load_state_dict(ckpt["normalizer"])

    # 5. 演示
    obs = env.reset()
    episode_reward = 0.0
    step_count = 0

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -15

        print("演示开始！按 ESC 或关闭窗口退出")

        while viewer.is_running():
            # 归一化观测
            norm_obs = obs_normalizer.normalize(obs)
            obs_tensor = torch.from_numpy(norm_obs).float().to(device)

            # 确定性的动作（无噪声）
            with torch.no_grad():
                action = model.act_inference(obs_tensor).cpu().numpy()

            obs, reward, done, _ = env.step(action)
            episode_reward += reward
            step_count += 1

            if done:
                # 缩放前 reward
                unscaled = episode_reward * 100
                print(f"摔倒！存活 {step_count} 步，累计奖励: {episode_reward:.3f} (缩放前: {unscaled:.1f})")
                episode_reward = 0.0
                step_count = 0
                obs = env.reset()

            viewer.sync()
            # 以真实时间速度播放
            time.sleep(env.dt)

    env.close()
    print("演示结束")


if __name__ == "__main__":
    eval_demo()
