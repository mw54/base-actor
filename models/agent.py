import torch
import torch.nn as nn
import torch.nn.functional as F

def reparametrize(mean:torch.Tensor, logstd:torch.Tensor, mask:torch.Tensor): 
    xi = torch.randn_like(mean)
    sample = (mean + xi * logstd.exp()).masked_fill(mask[:,:,None], 0.0)
    terms = -0.5 * xi**2 - logstd - 0.9189385332
    log_gaussian = terms.masked_fill(mask[:,:,None], 0.0).sum(dim=(1, -1))[:,None] / (~mask[:,:,None]).sum(dim=(1, -1), dtype=torch.float)[:,None]
    return sample, log_gaussian

def evaluate(sample:torch.Tensor, mean:torch.Tensor, logstd:torch.Tensor, mask:torch.Tensor):
    xi = (sample - mean) / logstd.exp()
    terms = -0.5 * xi**2 - logstd - 0.9189385332
    log_gaussian = terms.masked_fill(mask[:,:,None], 0.0).sum(dim=(1, -1))[:,None] / (~mask[:,:,None]).sum(dim=(1, -1), dtype=torch.float)[:,None]
    return log_gaussian

def divergence(this_mean:torch.Tensor, this_logstd:torch.Tensor, other_mean:torch.Tensor, other_logstd:torch.Tensor, mask:torch.Tensor):
    terms_mean = (this_mean - other_mean)**2 / (2 * other_logstd.exp()**2)
    terms_logstd = (other_logstd - this_logstd) + (2 * this_logstd).exp() / (2 * other_logstd.exp()**2) - 0.5
    kl_mean = terms_mean.masked_fill(mask[:,:,None], 0.0).sum(dim=(1, -1))[:,None] / (~mask[:,:,None]).sum(dim=(1, -1), dtype=torch.float)[:,None]
    kl_logstd = terms_logstd.masked_fill(mask[:,:,None], 0.0).sum(dim=(1, -1))[:,None] / (~mask[:,:,None]).sum(dim=(1, -1), dtype=torch.float)[:,None]
    return kl_mean, kl_logstd

def entropy(mean:torch.Tensor, logstd:torch.Tensor, mask:torch.Tensor):
    terms = logstd + 1.41893853
    entropy = terms.masked_fill(mask[:,:,None], 0.0).sum(dim=(1, -1))[:,None] / (~mask[:,:,None]).sum(dim=(1, -1), dtype=torch.float)[:,None]
    return entropy

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(1, max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float)[:,None]
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-6.9314718056 / d_model))
        pe[:,:,0::2] = torch.sin(position * div_term)
        pe[:,:,1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:,:x.size(1),:] # (batch, token, feature)
        return x
    
class AffineTanh(nn.Module):
    def __init__(self, scale, shift):
        super(AffineTanh, self).__init__()
        self.scale = scale
        self.shift = shift
        self.tanh = nn.Tanh()
        
    def forward(self, x:torch.Tensor):
        x = self.tanh(x) * self.scale + self.shift
        return x
        
class Conditioner(nn.Module):
    def __init__(self, *inputs_channels, hidden_channels, output_channels):
        super(Conditioner, self).__init__()
        self.inputs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_channels, hidden_channels),
                nn.SiLU()
            ) for input_channels in inputs_channels
        ])
        self.output = nn.Linear(len(inputs_channels) * hidden_channels, output_channels)

    def forward(self, *xs:torch.Tensor, mask:torch.Tensor):
        xs = [input(x) for input, x in zip(self.inputs, xs)]
        x = torch.cat(xs, dim=2)
        x = self.output(x).masked_fill(mask[:,:,None], 0.0)
        return x

class Policy(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers):
        super(Policy, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, hidden_channels=model_channels, output_channels=model_channels)
        self.encoder = PositionalEncoding(model_channels, max_len)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, 0.0, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.mean = nn.Sequential(
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, action_channels),
            AffineTanh(scale=1.0, shift=0.0)
        )
        self.logstd = nn.Sequential(
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, action_channels),
            AffineTanh(scale=2.0, shift=-2.0)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, mask=mask)
        x = self.encoder(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        mean = self.mean(x)
        logstd = self.logstd(x)
        return mean, logstd
    
    def sample(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, mask=mask)
        x = self.encoder(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        mean = self.mean(x)
        logstd = self.logstd(x)
        action, logprob = reparametrize(mean, logstd, mask)
        return action, logprob
    
class Value(nn.Module):
    def __init__(self, embedding_channels, state_channels, model_channels, max_len, num_heads, num_layers):
        super(Value, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, hidden_channels=model_channels, output_channels=model_channels)
        self.encoder = PositionalEncoding(model_channels, max_len)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, 0.0, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.value = nn.Sequential(
            nn.LayerNorm(model_channels),
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, 1)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, mask=mask)
        x = self.encoder(x)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = x.sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        value = self.value(x)
        return value

class Critic(nn.Module):
    def __init__(self, embedding_channels, state_channels, model_channels, max_len, num_heads, num_layers):
        super(Critic, self).__init__()
        self.value1 = Value(embedding_channels, state_channels, model_channels, max_len, num_heads, num_layers)
        self.value2 = Value(embedding_channels, state_channels, model_channels, max_len, num_heads, num_layers)
    
    def forward(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        value1 = self.value1(embedding, state, mask)
        value2 = self.value2(embedding, state, mask)
        return torch.cat([value1, value2], dim=-1)

    def evaluate(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        value1 = self.value1(embedding, state, mask)
        value2 = self.value2(embedding, state, mask)
        return torch.min(value1, value2)
