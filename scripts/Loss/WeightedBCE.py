"""Group weighting and distributed BCE reductions for PSM and pair scores."""
import math

import torch
from torch.nn import functional as F
import torch.distributed as dist

from Utils.bce_groups import GROUP_NAMES


def group_weights(config):
    if config is None:
        return torch.ones(len(GROUP_NAMES), dtype=torch.float32)
    if not isinstance(config, dict) or set(config) != set(GROUP_NAMES):
        raise ValueError(f'Group weights require exactly {GROUP_NAMES}')
    values = [config[name] for name in GROUP_NAMES]
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values) or max(values) <= 0:
        raise ValueError('Group weights must be finite, nonnegative, with positive total mass')
    return torch.tensor([v / max(values) for v in values], dtype=torch.float32)


def bce_reductions(args):
    psm = args.get_config('Loss', 'bce_reduction', 'sample_mean')
    pair = args.get_config('Loss', 'pair_bce_reduction', psm)
    if psm not in ('sample_mean', 'group_mean') or pair not in ('sample_mean', 'group_mean'):
        raise ValueError('BCE reduction must be sample_mean or group_mean')
    return psm, pair


def weighted_bce(logits, labels, groups, keep, weights, prefix, reduction='sample_mean'):
    """DDP-global sample mean or weighted mean of nonempty group means.

    group_mean first averages each group over eligible samples across ALL ranks,
    then weights those means. Missing/zero-weight groups contribute no mass.
    """
    if reduction not in ('sample_mean', 'group_mean'):
        raise ValueError('BCE reduction must be sample_mean or group_mean')
    if logits.shape != labels.shape or groups.shape != labels.shape or keep.shape != labels.shape:
        raise ValueError('Expected one logit, label, group and eligibility flag per PSM')
    if groups.dtype != torch.long or keep.dtype != torch.bool:
        raise ValueError('Groups must be int64 and eligibility must be boolean')
    if ((labels != 0) & (labels != 1)).any() or ((groups < 0) | (groups > 2)).any():
        raise ValueError('Expected binary labels and target/decoy/entrapment groups')
    if ((groups == 0) != (labels == 1)).any():
        raise ValueError('Target/negative source groups disagree with labels')
    values = F.binary_cross_entropy_with_logits(logits.float(), labels.float(), reduction='none')
    membership = F.one_hot(groups, len(GROUP_NAMES)).to(values.dtype) * keep[:, None]
    sums = (values[:, None] * membership).sum(0)
    counts = membership.sum(0)
    stats = torch.stack((sums.detach(), counts))
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(stats)
    global_sums, global_counts = stats.unbind()
    if reduction == 'group_mean':
        active_weights = weights * (global_counts > 0)
        effective_weights = active_weights / global_counts.clamp_min(1)
        denominator = active_weights.sum().clamp_min(1e-12)
    else:
        effective_weights = weights
        denominator = global_counts.dot(weights).clamp_min(1e-12)
    local_sum = sums.dot(effective_weights)
    loss = global_sums.dot(effective_weights) / denominator + (local_sum - local_sum.detach()) * world / denominator
    metrics = {}
    for name, total, count in zip(GROUP_NAMES, global_sums.tolist(), global_counts.tolist()):
        metrics[f'{prefix}_{name}_count'] = int(count)
        if count:
            metrics[f'{prefix}_{name}'] = total / count
    return loss, metrics
