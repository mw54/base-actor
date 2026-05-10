import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as params
import torch.nn.functional as F

def compute_padding(kernel_size, stride=1, dilation=1, input_len=None, output_len=None):
    if (input_len is not None) and (output_len is not None):
        total_padding = (output_len - 1) * stride + (dilation * (kernel_size - 1) + 1) - input_len
    else:
        total_padding = (kernel_size - 1) * dilation - stride + 1
    if total_padding % 2 == 0:
        padding = total_padding // 2
    else:
        raise ValueError("padding is not an integer")
    return padding

def reparametrize(mean:torch.Tensor, logstd:torch.Tensor, mask:torch.Tensor): # (batch, channel, sequence)
    xi = torch.randn_like(mean)
    sample = (mean + xi * logstd.exp()).masked_fill(mask[:,None,:], 0.0)
    terms = (-0.5 * xi**2 - logstd - 0.9189385332).masked_fill(mask[:,None,:], 0.0)
    log_gaussian = terms.sum(dim=(1, -1)) / (~mask).sum(dim=-1, dtype=torch.float)
    return sample, log_gaussian[:,None]

def squash(sample:torch.Tensor, mask:torch.Tensor): # (batch, channel, sequence)
    squashed = torch.tanh(sample).masked_fill(mask[:,None,:], 0.0)
    terms = (1.3862943611 - 2 * sample - 2 * F.softplus(-2 * sample)).masked_fill(mask[:,None,:], 0.0)
    log_jacobian = terms.sum(dim=(1, -1)) / (~mask).sum(dim=-1, dtype=torch.float)
    return squashed, log_jacobian[:,None]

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
    def __init__(self, *inputs_channels, hidden_channels, output_channels, conv_kernel):
        super(Conditioner, self).__init__()
        conv_padding = compute_padding(conv_kernel)
        self.inputs = nn.ModuleList([
            nn.Sequential(
                params.spectral_norm(nn.Conv1d(input_channels, hidden_channels, conv_kernel, 1, conv_padding)),
                nn.SiLU()
            ) for input_channels in inputs_channels
        ])
        self.output = params.spectral_norm(nn.Conv1d(len(inputs_channels) * hidden_channels, output_channels, conv_kernel, 1, conv_padding))

    def forward(self, *xs:torch.Tensor, mask:torch.Tensor):
        xs = [input(x) for input, x in zip(self.inputs, xs)]
        x = torch.cat(xs, dim=1)
        x = self.output(x).masked_fill(mask[:,None,:], 0.0)
        return x

class Policy(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers):
        super(Policy, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, hidden_channels=model_channels, output_channels=model_channels, conv_kernel=conv_kernel)
        self.pe = PositionalEncoding(model_channels, max_len)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, 0.0, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        conv_padding = compute_padding(conv_kernel)
        self.mean = nn.Sequential(
            params.spectral_norm(nn.Conv1d(model_channels, 4 * model_channels, conv_kernel, 1, conv_padding)),
            nn.SiLU(),
            params.spectral_norm(nn.Conv1d(4 * model_channels, action_channels, conv_kernel, 1, conv_padding))
        )
        self.logstd = nn.Sequential(
            nn.Conv1d(model_channels, 4 * model_channels, conv_kernel, 1, conv_padding),
            nn.SiLU(),
            nn.Conv1d(4 * model_channels, action_channels, conv_kernel, 1, conv_padding),
            AffineTanh(scale=4.0, shift=-2.0)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, mask=mask)
        x = self.pe(x.permute(0, 2, 1))
        x = self.transformer(x, src_key_padding_mask=mask).permute(0, 2, 1)
        action_mean = self.mean(x).masked_fill(mask[:,None,:], 0.0)
        action_logstd = self.logstd(x).masked_fill(mask[:,None,:], 0.0)
        return action_mean, action_logstd

class Value(nn.Module):
    def __init__(self, embedding_channels, state_channels, action_channels, model_channels, conv_kernel, max_len, num_heads, num_layers):
        super(Value, self).__init__()
        self.conditioner = Conditioner(embedding_channels, state_channels, action_channels, hidden_channels=model_channels, output_channels=model_channels, conv_kernel=conv_kernel)
        self.pe = PositionalEncoding(model_channels, max_len)
        layer = nn.TransformerEncoderLayer(model_channels, num_heads, 4 * model_channels, 0.0, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.value = nn.Sequential(
            nn.LayerNorm(model_channels),
            nn.Linear(model_channels, 4 * model_channels),
            nn.SiLU(),
            nn.Linear(4 * model_channels, 1)
        )

    def forward(self, embedding:torch.Tensor, state:torch.Tensor, action:torch.Tensor, mask:torch.Tensor):
        x = self.conditioner(embedding, state, action, mask=mask)
        x = self.pe(x.permute(0, 2, 1))
        x = self.transformer(x, src_key_padding_mask=mask)
        x = x.sum(dim=1) / (~mask).sum(dim=1, keepdim=True)
        value = self.value(x)
        return value
