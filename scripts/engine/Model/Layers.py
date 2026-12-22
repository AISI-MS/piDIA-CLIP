"""Shared layers used by the v3.3 encoders."""
import torch
from torch import nn

def mlp(input_dim, hidden_dim, output_dim, dropout):
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(),
                         nn.LayerNorm(hidden_dim), nn.Dropout(dropout),
                         nn.Linear(hidden_dim, output_dim), nn.LayerNorm(output_dim))

def encoder(args, layers):
    d = args.get_config('Model', 'd_model', 512)
    heads = args.get_config('Model', 'n_head', 8)
    if d <= 0 or heads <= 0 or d % heads or d % 2 or layers < 1:
        raise ValueError('Require positive layers, even d_model divisible by n_head')
    return nn.TransformerEncoder(nn.TransformerEncoderLayer(
        d, heads, args.get_config('Model', 'hidden_layer', 512),
        args.get_config('Model', 'dropout', 0.15), activation='gelu',
        batch_first=True, norm_first=True), layers, norm=nn.LayerNorm(d),
        enable_nested_tensor=False)

def with_cls_mask(valid):
    return torch.cat((torch.zeros_like(valid[:, :1]), ~valid), dim=1)
