import torch
import torch.nn as nn
import random
import modules

class Actor(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout, stochastic=True):
        super(Actor, self).__init__()
        self.policy = modules.Policy(embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout)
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

class Critics(nn.Module):
    def __init__(self, ensemble_size, embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout):
        super(Critics, self).__init__()
        self.ensemble = nn.ModuleList([
            modules.Value(embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout)
            for _ in range(ensemble_size)
        ])
    
    def forward(self, embedding, state, action, mask):
        values = torch.cat([critic(embedding, state, action, mask) for critic in self.ensemble], dim=1)
        return values

    def evaluate(self, embedding, state, action, mask, subset_size=None):
        if subset_size is not None:
            subset = random.choices(self.ensemble, k=subset_size)
            values = torch.cat([critic(embedding, state, action, mask) for critic in subset], dim=1)
            values = torch.min(values, dim=1, keepdim=True).values
        else:
            values = torch.cat([critic(embedding, state, action, mask) for critic in self.ensemble], dim=1)
            values = torch.mean(values, dim=1, keepdim=True)
        return values
