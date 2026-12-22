"""Sequence-derived candidate ions. No candidate m/z enters this module."""
import math

import torch
from torch import nn

from .CommonModel import encoder, mlp, with_cls_mask


def pool_fragments(residues, residue_valid, lengths, ion_type, fragment_length, valid):
    """Vectorized interval mean, [B,L,D] -> [B,F,D], excluding special/pad tokens.

    residues starts at the first amino acid; SEP/right padding have a false mask.
    Types b/a/c select prefixes; y/x/z select suffixes of each real peptide.
    Invalid annotations produce zero vectors and never index outside the tensor.
    """
    supported = (ion_type >= 1) & (ion_type <= 6)
    usable = valid & supported & (fragment_length > 0) & (fragment_length < lengths[:, None])
    n = torch.where(usable, fragment_length, 0)
    is_suffix = (ion_type == 2) | (ion_type == 5) | (ion_type == 6)
    end = torch.where(is_suffix, lengths[:, None].expand_as(n), n)
    start = end - n
    # Explicit FP32 accumulation, including under BF16 autocast.
    h = residues.float().masked_fill(~residue_valid[..., None], 0)
    prefix = torch.cat((torch.zeros_like(h[:, :1]), h.cumsum(1)), 1)
    end = end.clamp(0, h.shape[1])
    start = start.clamp(0, h.shape[1])
    summed = prefix.gather(1, end[..., None].expand(-1, -1, h.shape[-1]))
    summed = summed - prefix.gather(1, start[..., None].expand(-1, -1, h.shape[-1]))
    return (summed / n.clamp_min(1)[..., None]).masked_fill(~usable[..., None], 0)


class SequenceCandidateEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.get_config('Model', 'd_model')
        hidden = args.get_config('Model', 'hidden_layer')
        dropout = args.get_config('Model', 'dropout')
        self.padding = args.get_config('Database', 'padding_token', 28)
        self.cls_id = args.get_config('Model', 'sequence_cls_id', 29)
        self.sep_id = args.get_config('Model', 'sequence_sep_id', 27)
        self.aa = nn.Embedding(32, d, padding_idx=self.padding)
        self.mods = nn.Embedding(args.get_config('Model', 'max_modification', 16), d)
        self.charge = nn.Embedding(args.get_config('Model', 'max_charge', 10), d)
        self.sequence_encoder = encoder(args, args.get_config('Model', 'peptide_encoding_layer_num', 3))
        self.ion_encoder = encoder(args, args.get_config('Model', 'candidate_ion_layers', 2))
        self.level = nn.Embedding(2, d)
        self.isotope = nn.Linear(4, d, bias=False)
        self.register_buffer('isotope_onehot', torch.eye(4), persistent=False)
        self.ion_type = nn.Embedding(7, d, padding_idx=0)
        self.fragment_charge = nn.Embedding(args.get_config('Model', 'max_charge', 10), d, padding_idx=0)
        self.loss_type = nn.Embedding(len(args.get_config('Model', 'fragment_loss_vocab')), d, padding_idx=0)
        self.residue_projection = nn.Linear(d, d)
        self.length_projection = mlp(2, hidden, d, dropout)
        self.ion_norm = nn.LayerNorm(d)

    def forward(self, data):
        ids, mods, charge = data['peptide_ids'], data['modification_ids'], data['charge']
        lengths = data['peptide_length']
        pos = torch.arange(ids.shape[1], device=ids.device)[None]
        residue_valid = (pos >= 1) & (pos <= lengths[:, None])
        seq_mask = ids == self.padding
        expected_padding = pos > lengths[:, None] + 1
        if (lengths < 1).any() or (lengths + 2 > ids.shape[1]).any():
            raise ValueError('Invalid peptide length excluding CLS/SEP')
        if not torch.equal(seq_mask, expected_padding) or (ids[:, 0] != self.cls_id).any():
            raise ValueError('Expected CLS, residues, SEP, then right padding')
        if (ids.gather(1, (lengths + 1)[:, None]) != self.sep_id).any():
            raise ValueError('Expected SEP immediately after the real residues')
        if (((ids == self.cls_id) | (ids == self.sep_id)) & residue_valid).any():
            raise ValueError('Special token inside peptide residues')
        h = self.aa(ids) + self.mods(mods.masked_fill(seq_mask, 0)) + self.charge(charge)[:, None]
        freq = torch.exp(torch.arange(0, h.shape[-1], 2, device=h.device).float()
                         * (-math.log(10000.0) / h.shape[-1]))
        angle = pos[0].float()[:, None] * freq
        position = torch.stack((angle.sin(), angle.cos()), -1).flatten(-2)
        h = self.sequence_encoder(h + position.to(h.dtype), src_key_padding_mask=seq_mask)
        h = h.masked_fill(seq_mask[..., None], 0)

        frag_valid = data['fragment_valid'] & data['fragment_annotation_valid']
        types, n = data['fragment_type_id'], data['fragment_length']
        charges = data['fragment_charge']
        legal = (types >= 1) & (types <= 6) & (n > 0) & (n < lengths[:, None])
        legal = legal & (charges > 0) & (charges < self.fragment_charge.num_embeddings)
        if (frag_valid & ~legal).any():
            raise ValueError('Valid fragment annotation has invalid type, length or charge')
        pooled = pool_fragments(h[:, 1:], residue_valid[:, 1:], lengths, types, n, frag_valid)
        safe_n = n.masked_fill(~frag_valid, 0).float()
        length_features = torch.stack((safe_n, safe_n / lengths[:, None].clamp_min(1)), -1)
        fragments = (self.residue_projection(pooled.to(h.dtype))
                     + self.ion_type(types.masked_fill(~frag_valid, 0))
                     + self.fragment_charge(charges.masked_fill(~frag_valid, 0))
                     + self.loss_type(data['fragment_loss_id'].masked_fill(~frag_valid, 0))
                     + self.length_projection(length_features.to(h.dtype)) + self.level.weight[1])
        precursors = (h[:, :1] + self.isotope(self.isotope_onehot.to(h.dtype))[None]
                      + self.level.weight[0])
        valid = torch.cat((data['precursor_valid'], frag_valid), 1)
        ions = self.ion_norm(torch.cat((precursors, fragments), 1)).masked_fill(~valid[..., None], 0)
        padding = with_cls_mask(valid)
        tokens = self.ion_encoder(torch.cat((h[:, :1], ions), 1), src_key_padding_mask=padding)
        return tokens.masked_fill(padding[..., None], 0), h, seq_mask, valid
