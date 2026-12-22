"""Late-fusion RT evidence. Scale is fixed in minutes, not fitted at runtime."""
import math

import torch
from torch import nn


class RTEmbedding(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.output_dim = args.get_config('Model', 'rt_embedding.output_dim', 32)
        hidden = args.get_config('Model', 'rt_embedding.hidden_dim', 64)
        dropout = args.get_config('Model', 'rt_embedding.dropout', 0.1)
        scale = args.get_config('Model', 'rt_embedding.scale_min')
        if scale is None or not math.isfinite(float(scale)) or float(scale) <= 0:
            raise ValueError('Model.rt_embedding.scale_min must be finite and positive')
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (hidden, self.output_dim)):
            raise ValueError('RT embedding dimensions must be positive integers')
        if not 0 <= dropout < 1:
            raise ValueError('RT dropout must be in [0, 1)')
        # Configuration signature protects against changing this persisted scale on resume.
        self.register_buffer('scale_min', torch.tensor(float(scale), dtype=torch.float64))
        self.mlp = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, self.output_dim))

    def transform(self, delta, valid):
        if delta.ndim != 2 or delta.shape[1] != 1 or valid.shape != delta.shape:
            raise ValueError('RT inputs must both have shape [B, 1]')
        if valid.dtype != torch.bool:
            raise ValueError('rt_diff_valid must be boolean')
        delta = delta.float()
        if not torch.isfinite(delta.masked_select(valid)).all():
            raise ValueError('Valid RT differences must be finite')
        delta = torch.where(valid, delta, torch.zeros_like(delta))
        # Stable log(1 + abs(delta) / scale), even for extreme float32 differences.
        scale = self.scale_min.float()
        magnitude = torch.logaddexp(delta.abs().clamp_min(torch.finfo(torch.float32).tiny).log(),
                                    scale.log()) - scale.log()
        signed = delta.sign() * magnitude
        return torch.cat([signed, signed.abs(), valid.float()], dim=-1)

    def forward(self, delta, valid):
        features = self.transform(delta, valid).to(self.mlp[0].weight.dtype)
        embedding = self.mlp(features)
        # Always execute MLP, including all-missing batches: keeps DDP graph consistent.
        return embedding * valid.to(embedding.dtype)
