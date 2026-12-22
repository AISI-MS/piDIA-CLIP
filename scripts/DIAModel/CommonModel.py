"""Checkpoint loading and layers shared by the two model encoders."""
import torch
from torch import nn


class BasicModel(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        if args.get_config('General', 'dtype') == 'float':
            self.dtype = torch.float32
        else:
            self.dtype = torch.half

    def load(self, file_path):
        """
        :param file_path: (str): 模型参数文件的路径
        """
        checkpoint = torch.load(file_path, map_location='cpu', weights_only=True)
        state_dict = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        state_dict = {key.removeprefix('module.'): value for key, value in state_dict.items()}
        self.load_state_dict(state_dict)
        self.to(self.dtype)
        print(f"load model from {file_path}, dtype: {self.dtype}")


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
