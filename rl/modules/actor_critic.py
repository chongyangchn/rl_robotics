import torch
import torch.nn as nn
from torch.distributions import Normal


class ActorCritic(nn.modules):
    def __int__(
            self,
            num_actor_obs,
            num_critic_obs,
            num_actions,
            actor_hidden_dim[256, 256, 256], 
            critic_hidden_dim=[256, 256, 256],
            activation="elu"
            init_noise_std,
            noise_std_type: str="scalar",
            **kwargs,
            ):
    
        super.__init__()

        self.num_actor_obs = num_actor_obs
        self.num_critic_obs = num_critic_obs