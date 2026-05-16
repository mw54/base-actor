import torch
import torch.nn as nn
import torch.nn.functional as F

def reparametrize(mean:torch.Tensor, logstd:torch.Tensor, mask:torch.Tensor): 
    xi = torch.randn_like(mean)
    sample = (mean + xi * logstd.exp()).masked_fill(mask[:,:,None], 0.0)
    terms = (-0.5 * xi**2 - logstd - 0.9189385332).masked_fill(mask[:,:,None], 0.0)
    log_gaussian = terms.sum(dim=(1, -1))[:,None] / (~mask).sum(dim=-1, dtype=torch.float)[:,None]
    return sample, log_gaussian

def squash(sample:torch.Tensor, mask:torch.Tensor): # (batch, channel, sequence)
    squashed = torch.tanh(sample).masked_fill(mask[:,:,None], 0.0)
    terms = (1.3862943611 - 2 * sample - 2 * F.softplus(-2 * sample)).masked_fill(mask[:,:,None], 0.0)
    log_jacobian = terms.sum(dim=(1, -1))[:,None] / (~mask).sum(dim=-1, dtype=torch.float)[:,None]
    return squashed, log_jacobian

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
    def __init__(self, *inputs_channels, hidden_channels, output_channels, max_len, dropout):
        super(Conditioner, self).__init__()
        self.inputs = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.SiLU(),
                nn.Dropout(dropout)
            ) for input_channels in inputs_channels
        ])
        self.output = nn.Sequential(
            nn.Linear(len(inputs_channels) * hidden_channels, output_channels),
            nn.LayerNorm(output_channels),
            PositionalEncoding(output_channels, max_len),
            nn.Dropout(dropout)
        )

    def forward(self, *xs:torch.Tensor, mask:torch.Tensor):
        xs = [input(x) for input, x in zip(self.inputs, xs)]
        x = torch.cat(xs, dim=2)
        x = self.output(x).masked_fill(mask[:,:,None], 0.0)
        return x

class Policy(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout):
        super(Policy, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, hidden_channels=model_channels, output_channels=model_channels, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, dropout, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.mean = nn.Sequential(
            nn.LayerNorm(model_channels),
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, action_channels)
        )
        self.logstd = nn.Sequential(
            nn.LayerNorm(model_channels),
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, action_channels),
            AffineTanh(scale=4.0, shift=-2.0)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, mask=mask)
        x = self.transformer(x, src_key_padding_mask=mask)
        action_mean = self.mean(x).masked_fill(mask[:,:,None], 0.0)
        action_logstd = self.logstd(x).masked_fill(mask[:,:,None], 0.0)
        return action_mean, action_logstd

class Value(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, max_len, num_heads, num_layers, dropout):
        super(Value, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, action_channels, hidden_channels=model_channels, output_channels=model_channels, max_len=max_len, dropout=dropout)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, dropout, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.value = nn.Sequential(
            nn.LayerNorm(model_channels),
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(4 * model_channels, 1)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, action:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, action, mask=mask)
        x = self.transformer(x, src_key_padding_mask=mask)
        x = x.sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        value = self.value(x)
        return value
