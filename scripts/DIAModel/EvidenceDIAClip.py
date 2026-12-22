"""v3.3 raw observation evidence with the baseline candidate/decoder/loss structure."""
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .CommonModel import BasicModel, mlp, with_cls_mask
from .RawEvidence import trace_evidence, physical_features
from .RawSupportContract import (
    ARCHITECTURE, TIME_NAMES, SUMMARY_NAMES, RELATION_NAMES, EVIDENCE_NAMES, validate_model_config,
)
from .RTEmbedding import RTEmbedding
from .SequenceCandidateEncoder import SequenceCandidateEncoder


class RelationAttention(nn.Module):
    """Ion self-attention with full-trajectory correlation/lag edge features."""
    def __init__(self, d, heads, hidden, dropout):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, d // heads, dropout
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.relation = nn.Sequential(nn.Linear(len(RELATION_NAMES), 32), nn.GELU(), nn.Linear(32, heads))
        self.correlation_scale = nn.Parameter(torch.zeros(heads))
        self.lag_scale = nn.Parameter(torch.zeros(heads))
        self.ff = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens, relations, padding):
        b, n, d = tokens.shape
        q, k, v = self.qkv(self.norm1(tokens)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        bias = self.relation(relations.to(self.relation[0].weight.dtype)).permute(0, 3, 1, 2)
        physical = (F.softplus(self.correlation_scale)[None, :, None, None] * relations[:, None, :, :, 0]
                    - F.softplus(self.lag_scale)[None, :, None, None] * relations[:, None, :, :, 1])
        bias = bias + physical
        # CLS has no artificial physical relation and is always a valid key.
        bias = F.pad(bias, (1, 0, 1, 0)).masked_fill(padding[:, None, None, :], float('-inf'))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype),
                                            dropout_p=self.dropout if self.training else 0.0)
        tokens = tokens + self.drop(self.out(out.transpose(1, 2).reshape(b, n, d)))
        tokens = tokens + self.drop(self.ff(self.norm2(tokens)))
        return tokens.masked_fill(padding[..., None], 0)


class WholeTraceEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        d, hidden = args.get_config('Model', 'd_model'), args.get_config('Model', 'hidden_layer')
        heads, dropout = args.get_config('Model', 'n_head'), args.get_config('Model', 'dropout')
        self.rt_dim = args.get_config('Model', 'rt_dim')
        channels = args.get_config('Model', 'trace_channels', 32)
        self.ppm_scale = float(args.get_config('Model', 'xic_ppm_scale', 10))
        self.direct_counts = args.get_config('Model', 'direct_count_features')
        self.use_mz = args.get_config('Model', 'xic_use_theoretical_mz', True)
        self.max_mz = float(args.get_config('Model', 'max_mz_range', 2500))
        if self.rt_dim < 2 or channels < 1 or self.ppm_scale <= 0 or self.max_mz <= 0:
            raise ValueError('Invalid trace dimensions or mass scales')
        if not isinstance(self.use_mz, bool):
            raise ValueError('xic_use_theoretical_mz must be boolean')
        self.temporal = nn.Sequential(nn.Conv1d(len(TIME_NAMES), channels, 3, padding=1), nn.GELU(),
                                      nn.Conv1d(channels, channels, 3, padding=1), nn.GELU())
        self.trace_projection = mlp(channels * self.rt_dim + len(SUMMARY_NAMES), hidden, d, dropout)
        self.level = nn.Embedding(2, d)
        if self.use_mz:
            bins = args.get_config('Model', 'mz_bins', 512)
            width_factor = float(args.get_config('Model', 'mz_rbf_width_factor', 2.0))
            if bins < 2 or not math.isfinite(width_factor) or width_factor <= 0:
                raise ValueError('Require mz_bins >= 2 and finite positive RBF width factor')
            self.register_buffer('mz_centers', torch.linspace(0, self.max_mz, bins))
            self.mz_width = self.max_mz / (bins - 1) * width_factor
            self.mass_projection = nn.Linear(bins + 1, d)
        self.cls = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([RelationAttention(d, heads, hidden, dropout)
                                    for _ in range(args.get_config('Model', 'xic_ion_layers', 2))])
        if not self.blocks:
            raise ValueError('xic_ion_layers must be positive')
        self.norm = nn.LayerNorm(d)

    def forward(self, chrom, rt, mz, valid, levels, data):
        if chrom.shape[-1] != self.rt_dim or rt.shape != (chrom.shape[0], self.rt_dim):
            raise ValueError('Expected XIC [B,N,T] and shared RT [B,T]')
        ev = trace_evidence(chrom, rt, valid, data, self.ppm_scale, self.direct_counts)
        b, n = valid.shape
        temporal = self.temporal(ev['channels'].reshape(b*n, len(TIME_NAMES), self.rt_dim).to(self.temporal[0].weight.dtype))
        raw = self.trace_projection(torch.cat((temporal.reshape(b,n,-1), ev['summary'].to(temporal.dtype)), -1))
        raw = raw + self.level(levels)
        if self.use_mz:
            # This is a theoretical tag on observed signal, never a reconstructed
            # measured centroid. Empty traces cannot copy a candidate mass.
            with torch.autocast(device_type=mz.device.type, enabled=False):
                mass = mz.float().masked_fill(~valid, 0)
                rbf = torch.exp(-0.5 * ((mass[..., None] - self.mz_centers.float()) / self.mz_width).square())
                mass_features = torch.cat((rbf, mass[..., None] / self.max_mz), -1)
            tag = self.mass_projection(mass_features.to(self.mass_projection.weight.dtype))
            raw = raw + tag * ev['signal'].float().unsqueeze(-1)
        raw = raw.masked_fill(~valid[..., None], 0)
        padding = with_cls_mask(valid)
        tokens = torch.cat((self.cls.expand(b, -1, -1), raw), 1)
        for block in self.blocks:
            tokens = block(tokens, ev['relations'], padding)
        return self.norm(tokens).masked_fill(padding[..., None], 0), raw, ev


class EvidenceEncoding(nn.Module):
    def __init__(self, args):
        super().__init__()
        d = args.get_config('Model', 'd_model')
        self.n_pre, self.n_frag = 4, args.get_config('Model', 'ion_num')
        self.candidate = SequenceCandidateEncoder(args)
        self.xic = WholeTraceEncoder(args)
        self.register_buffer('levels', torch.tensor([0] * self.n_pre + [1] * self.n_frag), persistent=False)
        z = args.get_config('Model', 'projection_dim', 128)
        self.peptide_projection = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, z))
        self.spectrum_projection = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, z))

    def forward(self, data):
        mz = torch.cat((data['precursor_mz'], data['fragment_mz']), 1)
        valid = torch.cat((data['precursor_valid'], data['fragment_valid']), 1)
        if valid.dtype != torch.bool or valid.shape != mz.shape or mz.shape[1] != len(self.levels):
            raise ValueError('Ion masks must align with configured precursor/fragment slots')
        if not torch.allclose(data['precursor_RT'].float(), data['fragment_RT'].float(), atol=1e-6, rtol=1e-6):
            raise ValueError('MS1 and MS2 require the same RT grid; rebuild incompatible cache')
        p, residues, seq_mask, candidate_valid = self.candidate(data)
        chrom = torch.cat((data['precursor_chrom'], data['fragment_chrom']), 1)
        x, raw, ev = self.xic(chrom, data['fragment_RT'], mz, valid, self.levels, data)
        return dict(peptide_tokens=p, spectrum_tokens=x, raw_trace_tokens=raw,
                    residue_tokens=residues, sequence_padding=seq_mask, ion_valid=valid,
                    candidate_valid=candidate_valid, evidence=ev,
                    peptide_feature=F.normalize(self.peptide_projection(p[:, 0]).float(), dim=-1),
                    spec_feature=F.normalize(self.spectrum_projection(x[:, 0]).float(), dim=-1))


class PhysicalEvidenceDecoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        d, hidden = args.get_config('Model', 'd_model'), args.get_config('Model', 'hidden_layer')
        dropout = args.get_config('Model', 'dropout')
        self.use_library = args.get_config('Model', 'use_library_intensity', True)
        self.use_rt = args.get_config('Model', 'rt_embedding.enabled', False)
        self.match = mlp(4 * d + 4, hidden, d, dropout)
        self.global_match = mlp(4 * d, hidden, d, dropout)
        self.physical = mlp(len(EVIDENCE_NAMES), hidden, d, dropout)
        self.score_token = nn.Parameter(torch.empty(1, 1, d))
        nn.init.normal_(self.score_token, std=0.02)
        self.memory_type = nn.Embedding(4, d)
        if self.use_rt:
            self.rt_embedding = RTEmbedding(args)
            self.rt_projection = nn.Linear(self.rt_embedding.output_dim + 1, d)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(
            d, args.get_config('Model', 'n_head'), hidden, dropout,
            activation='gelu', batch_first=True, norm_first=True),
            args.get_config('Model', 'decoding_layer_num', 2), norm=nn.LayerNorm(d))
        self.classifier = nn.Sequential(nn.Linear(3 * d + 1, hidden), nn.GELU(), nn.LayerNorm(hidden),
                                        nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, encoded, data):
        p, x, valid = encoded['peptide_tokens'], encoded['spectrum_tokens'], encoded['ion_valid']
        with torch.autocast(device_type=p.device.type, enabled=False):
            scalar, local = physical_features(encoded, data, self.use_library)
        matching = self.match(torch.cat((p[:, 1:], x[:, 1:], p[:, 1:] * x[:, 1:],
                                         (p[:, 1:] - x[:, 1:]).abs(), local.to(p.dtype)), -1))
        matching = matching.masked_fill(~encoded['candidate_valid'][..., None], 0)
        global_matching = self.global_match(torch.cat((p[:, :1], x[:, :1], p[:, :1] * x[:, :1],
                                                       (p[:, :1] - x[:, :1]).abs()), -1))
        aux = self.physical(scalar.to(self.physical[0].weight.dtype))
        if self.use_rt:
            rt = self.rt_embedding(data['rt_diff'], data['rt_diff_valid'])
            aux = aux + self.rt_projection(torch.cat((rt, data['rt_diff_valid'].to(rt.dtype)), -1))
        q = torch.cat((self.score_token.expand(p.shape[0], -1, -1), global_matching, matching), 1)
        memory = torch.cat((x + self.memory_type.weight[0],
                            encoded['raw_trace_tokens'] + self.memory_type.weight[1],
                            encoded['residue_tokens'] + self.memory_type.weight[2],
                            aux[:, None] + self.memory_type.weight[3]), 1)
        memory_padding = torch.cat((with_cls_mask(valid), ~valid, encoded['sequence_padding'],
                                    torch.zeros_like(valid[:, :1])), 1)
        query_padding = torch.cat((torch.zeros_like(valid[:, :1]), with_cls_mask(encoded['candidate_valid'])), 1)
        decoded = self.decoder(q, memory, tgt_key_padding_mask=query_padding,
                                memory_key_padding_mask=memory_padding)
        similarity = (encoded['peptide_feature'] * encoded['spec_feature']).sum(-1, keepdim=True)
        logit = self.classifier(torch.cat((decoded[:, 0], x[:, 0], aux, similarity.to(x.dtype)), -1)).squeeze(-1)
        return dict(logit=logit, score=logit.sigmoid(), global_similarity=similarity.squeeze(-1),
                    physical_features=scalar)


class EvidenceDIAClip(BasicModel):
    ARCHITECTURE = ARCHITECTURE

    def __init__(self, args):
        validate_model_config(args)
        super().__init__(args)
        self.encoding_model = EvidenceEncoding(args)
        self.decoding_model = PhysicalEvidenceDecoder(args)
        scale = float(args.get_config('Model', 'pair_scale_init', 10))
        bias = float(args.get_config('Model', 'pair_bias_init', -2))
        if not math.isfinite(scale) or not 0 < scale <= 100 or not math.isfinite(bias):
            raise ValueError('Require finite pair bias and 0 < pair_scale_init <= 100')
        self.logit_scale = nn.Parameter(torch.tensor(math.log(scale)))
        self.logit_bias = nn.Parameter(torch.tensor(bias))
        config = {k: v for k, v in args.config['Model'].items() if k not in ('model_init', 'parameter_path')}
        # Historical checkpoints included this fixed identifier in the model signature.
        config['architecture'] = self.ARCHITECTURE
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).digest()
        self.register_buffer('_architecture_signature', torch.tensor(list(digest), dtype=torch.uint8))
        raw_digest = hashlib.sha256(json.dumps(args.get_config('Model', 'raw_support_contract'), sort_keys=True).encode()).digest()
        self.register_buffer('_raw_support_signature', torch.tensor(list(raw_digest), dtype=torch.uint8))

    def parameter_init(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
        # Start with a physical relation prior; learn residual edge corrections.
        for block in self.encoding_model.xic.blocks:
            nn.init.zeros_(block.relation[-1].weight)
            nn.init.zeros_(block.relation[-1].bias)

    def load_state_dict(self, state_dict, strict=True, assign=False):
        signature = state_dict.get('_architecture_signature')
        if signature is None or not torch.equal(signature.cpu(), self._architecture_signature.cpu()):
            raise RuntimeError('EvidenceDIAClip needs a matching v3.3 raw-support checkpoint; old weights are incompatible')
        if not strict:
            raise ValueError('Partial load is not a migration protocol; use matching strict checkpoint')
        return super().load_state_dict(state_dict, strict=True, assign=assign)

    def forward(self, data):
        signature = data['raw_support_signature']
        if signature.dtype != torch.uint8 or signature.shape != (data['peptide_ids'].shape[0], 32) or not torch.all(signature == self._raw_support_signature):
            raise ValueError('Input raw-support contract does not match this model')
        encoded = self.encoding_model(data)
        decoded = self.decoding_model(encoded, data)
        pair_logit = self.logit_scale.clamp(max=math.log(100)).exp() * decoded['global_similarity'] + self.logit_bias
        return dict(decoded, pair_logit=pair_logit, pair_score=pair_logit.sigmoid(),
                    peptide_feature=encoded['peptide_feature'], spec_feature=encoded['spec_feature'],
                    contrastive_valid=encoded['ion_valid'].any(-1))
