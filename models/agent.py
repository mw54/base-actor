import torch
import torch.nn as nn
import modules

class Actor(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers, stochastic=True):
        super(Actor, self).__init__()
        self.policy = modules.Policy(embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers)
        self.stochastic = stochastic
        
    def forward(self, embedding, state, mask):
        action_mean, action_logstd = self.policy(embedding, state, mask)
        if self.stochastic:
            action, log_gaussian = modules.reparametrize(action_mean, action_logstd, mask)
            action, log_jacobian = modules.squash(action, mask)
            return action, log_gaussian, log_jacobian
        else:
            action, _ = modules.squash(action_mean, mask)
            return action
            
class Critic(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers):
        super(Critic, self).__init__()
        self.value1 = modules.Value(embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers)
        self.value2 = modules.Value(embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers)

    def forward(self, embedding, state, action, mask):
        q1 = self.value1(embedding, state, action, mask)
        q2 = self.value2(embedding, state, action, mask)
        return q1, q2
