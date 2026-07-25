import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from rl.modules import ActorCritic


class PPO:
    def __init__(
            self,
            num_actor_obs,
            num_critic_obs,
            num_actions,
            gamma=0.99,
            lam=0.95,
            clip_epsilon=0.2,
            lr=3e-4,
            entropy_coef=0.001,
            value_loss_coef=0.5,
            update_epochs=3,
            batch_size=256,
    ):
        self.gamma = gamma
        self.lam = lam
        self.clip_epsilon = clip_epsilon
        self.lr = lr
        self.entropy_coef = entropy_coef
        self.value_loss_coef = value_loss_coef
        self.update_epochs = update_epochs
        self.batch_size = batch_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"PPO device: {self.device}")

        self.model = ActorCritic(
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dims=[256, 256],
            critic_hidden_dims=[256, 256],
            activation="elu",
            init_noise_std=0.6,
            noise_std_type="scalar",
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    def act(self, obs):
        """Training: sample action, return (action, log_prob, value)"""
        """Training: 单次 CPU-GPU 传输，返回 (action, log_prob, value)"""
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float().to(self.device)

        with torch.no_grad():
            action, log_prob, value = self.model.act_with_value(obs)

        # 打包成一个大 tensor，一次 .cpu().numpy() = 一次 CUDA 同步
        packed = torch.cat([
            action,                 # (act_dim,)
            log_prob.unsqueeze(0),  # (1,)
            value,                  # (1, 1)
        ])
        packed_np = packed.cpu().numpy()

        act_dim = action.shape[-1]
        action_np = packed_np[:act_dim]
        log_prob_np = packed_np[act_dim]
        value_np = packed_np[act_dim + 1]

        return action_np, log_prob_np, value_np
    
    def act_inference(self, obs):
        """Evaluation: deterministic action (no noise)"""
        if not isinstance(obs, torch.Tensor):
            obs = torch.from_numpy(obs).float().to(self.device)
        with torch.no_grad():
            action = self.model.act_inference(obs)
        return action.cpu().numpy()

    def update(self, buffer, last_value=None):
        """PPO update: GAE -> advantage normalization -> multi-epoch training"""
        # 1. convert buffer data to tensor
        states = torch.from_numpy(np.stack(buffer.states)).float().to(self.device)
        actions = torch.from_numpy(np.stack(buffer.actions)).float().to(self.device)
        log_probs_old = torch.from_numpy(np.stack(buffer.log_probs)).float().to(self.device)
        rewards = torch.from_numpy(np.stack(buffer.rewards)).float().to(self.device)
        dones = torch.from_numpy(np.stack(buffer.dones)).float().to(self.device)
        values = torch.from_numpy(np.stack(buffer.values)).float().to(self.device)

        # 2. GAE computation
        advantages = torch.zeros_like(rewards)
        returns = torch.zeros_like(rewards)
        gae = 0.0
        # next_value = 0.0
        next_value = last_value if last_value is not None else 0.0
        for t in reversed(range(len(rewards))):
            if dones[t]:
                next_value = 0.0
                gae = 0.0
            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.lam * (1.0 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = gae + values[t]
            next_value = values[t]

        # 3. advantage normalization
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # 4. multi-epoch mini-batch PPO update
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        num_updates = 0
        total_entropy = 0.0
        total_approx_kl = 0.0
        total_grad_norm = 0.0

        for _ in range(self.update_epochs):
            indices = np.arange(len(states))
            np.random.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                idx = indices[start:start + self.batch_size]

                self.model.update_distribution(states[idx])
                log_probs_now = self.model.get_actions_log_prob(actions[idx])
                values_now = self.model.evaluate(states[idx]).squeeze()
                entropy = self.model.entropy.mean()

                ratio = torch.exp(log_probs_now - log_probs_old[idx])
                log_ratio = log_probs_now - log_probs_old[idx]

                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()

                critic_loss = nn.MSELoss()(values_now, returns[idx])

                loss = actor_loss + self.value_loss_coef * critic_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()

                total_actor_loss += actor_loss.item()
                total_critic_loss += critic_loss.item()
                total_entropy += entropy.item()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                total_approx_kl += approx_kl
                total_grad_norm += grad_norm.item()
                num_updates += 1

        # Explained variance: 1 - Var(returns - values) / Var(returns)
        with torch.no_grad():
            explained_var = 1.0 - (returns - values).var() / (returns.var() + 1e-8)

        lr = self.optimizer.param_groups[0]['lr']

        return {
        "actor_loss": total_actor_loss / num_updates,
        "critic_loss": total_critic_loss / num_updates,
        "entropy": total_entropy / num_updates,
        "approx_kl": total_approx_kl / num_updates,
        "explained_variance": explained_var.item(),
        "grad_norm": total_grad_norm / num_updates,
        "learning_rate": lr,
    }

    def save(self, path):
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }, path)

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        print(f"Model loaded: {path}")
