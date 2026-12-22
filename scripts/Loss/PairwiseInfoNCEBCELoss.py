"""PSM BCE + real-pair BCE + directional multi-positive InfoNCE.

label=0 describes a bad PAIR, not an intrinsically wrong peptide identity.
P->X: same-ID trusted positive XICs are positive; all label=0 XICs are negative.
X->P: same-ID candidate peptides are positive regardless of their row label.
Only trusted label=1 rows are anchors; low-confidence targets are excluded.
"""
import math

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.nn.functional import all_gather
from torch.nn import functional as F

from .WeightedBCE import bce_reductions, group_weights, weighted_bce


def directional_infonce(p, x, ids, labels, eligible, valid, temperature=0.1, global_batch=True):
    """Fully vectorized local anchors x global keys; FP32 reductions.

    All ranks participate in gather backward, including ranks with zero anchors.
    Counts are reduced per direction because a direction without negatives is
    uninformative. DDP gradients use world/global_count, not mean-of-rank-means.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('InfoNCE temperature must be finite and positive')
    if p.ndim != 2 or p.shape != x.shape or any(t.shape != p.shape[:1] for t in (ids, labels, eligible, valid)):
        raise ValueError('Expected paired [B,D] embeddings and [B] metadata')
    if ids.dtype != torch.long or eligible.dtype != torch.bool or valid.dtype != torch.bool:
        raise ValueError('InfoNCE requires int64 identities and boolean eligibility/validity')
    if ((labels != 0) & (labels != 1)).any():
        raise ValueError('InfoNCE requires binary labels')
    p, x = F.normalize(p.float(), dim=-1), F.normalize(x.float(), dim=-1)
    keep = eligible & valid
    anchors = keep & (labels == 1)
    synchronized = dist.is_available() and dist.is_initialized()
    world = dist.get_world_size() if synchronized else 1
    if synchronized and global_batch:
        gathered = torch.cat(all_gather(torch.stack((p, x), 1)), 0)
        metadata = torch.stack((ids, keep.long(), anchors.long()), -1).contiguous()
        metadata_parts = [torch.empty_like(metadata) for _ in range(world)]
        dist.all_gather(metadata_parts, metadata)
        key_meta = torch.cat(metadata_parts)
        kp, kx = gathered[:, 0], gathered[:, 1]
        key_ids, key_keep, key_positive = key_meta[:, 0], key_meta[:, 1].bool(), key_meta[:, 2].bool()
    else:
        kp, kx, key_ids, key_keep, key_positive = p, x, ids, keep, anchors

    same = ids[:, None] == key_ids[None]
    positive = torch.stack((same & key_positive[None], same & key_keep[None]), 0)
    negative = key_keep[None, None] & ~positive
    useful = anchors[None] & positive.any(-1) & negative.any(-1)
    logits = torch.stack((p @ kx.T, x @ kp.T), 0) / temperature
    # Finite sentinel keeps the all-excluded/all-negative case finite; those
    # rows have zero weight. There is no 0 * -inf or empty mean.
    logits = logits.masked_fill(~key_keep[None, None], torch.finfo(logits.dtype).min)
    log_prob = F.log_softmax(logits, -1)
    weights = positive.float() / positive.sum(-1, keepdim=True).clamp_min(1)
    rows = -(log_prob.masked_fill(~positive, 0) * weights).sum(-1)
    # The graph includes both gathered towers on every rank, even with no anchors.
    local_sums = (rows * useful).sum(-1) + (kp.sum() + kx.sum()) * 0
    local_counts = useful.sum(-1).float()
    predicted = logits.argmax(-1, keepdim=True)
    local_correct = (positive.gather(-1, predicted).squeeze(-1) & useful).sum(-1).float()
    stats = torch.stack((local_sums.detach(), local_counts, local_correct))
    if synchronized:
        dist.all_reduce(stats)
    sums, counts, correct = stats.unbind(0)
    denominator = counts.clamp_min(1)
    per_direction = sums / denominator + (local_sums - local_sums.detach()) * world / denominator
    metrics = dict(infonce_p_to_x=(sums[0] / denominator[0]).item(),
                   infonce_x_to_p=(sums[1] / denominator[1]).item(),
                   infonce_p_anchor_count=int(counts[0].item()),
                   infonce_x_anchor_count=int(counts[1].item()),
                   infonce_p_top1=(correct[0] / denominator[0]).item(),
                   infonce_x_top1=(correct[1] / denominator[1]).item())
    return per_direction.mean(), metrics


class PairwiseInfoNCEBCELoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.classification_weight = float(args.get_config('Loss', 'classification_weight', 1.0))
        self.pair_weight = float(args.get_config('Loss', 'pair_weight', 1.0))
        self.infonce_weight = float(args.get_config('Loss', 'infonce_weight', 0.1))
        self.pair_warmup = float(args.get_config('Loss', 'pair_warmup_fraction', 0.05))
        self.infonce_warmup = float(args.get_config('Loss', 'infonce_warmup_fraction', 0.05))
        self.temperature = float(args.get_config('Loss', 'infonce_temperature', 0.1))
        self.global_batch = args.get_config('Loss', 'infonce_global_batch', True)
        weights = self.classification_weight, self.pair_weight, self.infonce_weight
        if not all(math.isfinite(v) and v >= 0 for v in weights) or self.classification_weight <= 0:
            raise ValueError('Require positive PSM weight and finite nonnegative auxiliary weights')
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in (self.pair_warmup, self.infonce_warmup)):
            raise ValueError('Warmup fractions must lie in [0,1]')
        if not math.isfinite(self.temperature) or self.temperature <= 0 or not isinstance(self.global_batch, bool):
            raise ValueError('Require positive finite temperature and boolean global batch')
        for option in ('triplet_ratio', 'ms2_weight', 'rank_weight'):
            if args.get_config('Loss', option, 0) != 0:
                raise ValueError(f'{option} is not supported by the three-term objective')
        config = args.get_config('Loss', 'bce_group_weights')
        pair_config = args.get_config('Loss', 'pair_group_weights', config)
        self.bce_reduction, self.pair_bce_reduction = bce_reductions(args)
        self.require_groups = (config is not None or pair_config is not None
                               or 'group_mean' in (self.bce_reduction, self.pair_bce_reduction))
        self.register_buffer('bce_weights', group_weights(config), persistent=False)
        self.register_buffer('pair_weights', group_weights(pair_config), persistent=False)
        self.effective_pair_weight = self.pair_weight
        self.effective_infonce_weight = self.infonce_weight

    def set_progress(self, completed_steps, total_steps):
        pair_steps = math.ceil(total_steps * self.pair_warmup)
        nce_steps = math.ceil(total_steps * self.infonce_warmup)
        self.effective_pair_weight = self.pair_weight * (min(max(completed_steps / pair_steps, 0), 1) if pair_steps else 1)
        self.effective_infonce_weight = self.infonce_weight * (min(max(completed_steps / nce_steps, 0), 1) if nce_steps else 1)

    def forward(self, output, label, bce_group=None):
        if bce_group is None:
            if self.require_groups:
                raise ValueError('Source-aware BCE requires bce_group')
            bce_group = (label == 0).long()
        eligible = output['psm_eligible'].bool()
        valid = output['contrastive_valid'].bool()
        psm, metrics = weighted_bce(output['logit'], label, bce_group, eligible, self.bce_weights, 'bce', self.bce_reduction)
        pair, pair_metrics = weighted_bce(output['pair_logit'], label, bce_group,
                                          eligible & valid, self.pair_weights, 'pair', self.pair_bce_reduction)
        nce, nce_metrics = directional_infonce(
            output['peptide_feature'], output['spec_feature'], output['contrastive_id'],
            label, eligible, valid, self.temperature, self.global_batch)
        loss = (self.classification_weight * psm + self.effective_pair_weight * pair
                + self.effective_infonce_weight * nce)
        metrics.update(pair_metrics)
        metrics.update(nce_metrics)
        with torch.no_grad():
            similarity = (F.normalize(output['peptide_feature'].float(), dim=-1)
                          * F.normalize(output['spec_feature'].float(), dim=-1)).sum(-1)
            membership = torch.stack((label == 1, label == 0)) & (eligible & valid)[None]
            similarity_stats = torch.stack(((similarity[None] * membership).sum(-1), membership.sum(-1).float()))
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(similarity_stats)
            means = similarity_stats[0] / similarity_stats[1].clamp_min(1)
            metrics.update(positive_pair_similarity=means[0].item(), negative_pair_similarity=means[1].item())
        metrics.update(category_loss=psm.detach().item(), pair_loss=pair.detach().item(),
                       infonce_loss=nce.detach().item(), pair_weight=self.effective_pair_weight,
                       infonce_weight=self.effective_infonce_weight,
                       psm_contribution=(self.classification_weight * psm).detach().item(),
                       pair_contribution=(self.effective_pair_weight * pair).detach().item(),
                       infonce_contribution=(self.effective_infonce_weight * nce).detach().item())
        return loss, metrics, f'Loss={loss.item():.4f} PSM={psm.item():.4f} pair={pair.item():.4f} NCE={nce.item():.4f}'
