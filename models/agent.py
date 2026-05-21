import torch
import torch.nn as nn
import random
import modules

class Actor(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, latent_channels, max_len, num_heads, encoder_layers, decoder_layers):
        super(Actor, self).__init__()
        self.policy = modules.Policy(embedding_channels, state_channels, action_channels, model_channels, latent_channels, max_len, num_heads, encoder_layers, decoder_layers)

    def forward(self, embedding, state, mask, stochastic=True):
        action_mean, action_logstd, action_score = self.policy(embedding, state, mask)
        if stochastic:
            action, log_gaussian = modules.reparametrize(action_mean, action_logstd)
            action, log_kronecker = modules.reconstruct(action_score, action)
            action, log_jacobian = modules.squash(action, mask)
            return action, log_gaussian, log_kronecker, log_jacobian
        else:
            action, _ = modules.reconstruct(action_score, action_mean)
            action, _ = modules.squash(action, mask)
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

    def evaluate(self, embedding, state, action, mask, sample=None, minimum=True):
        subset = random.sample(list(self.ensemble), k=sample) if sample is not None else self.ensemble
        values = torch.cat([critic(embedding, state, action, mask) for critic in subset], dim=1)
        values = torch.min(values, dim=1, keepdim=True).values if minimum else torch.mean(values, dim=1, keepdim=True)
        return values
