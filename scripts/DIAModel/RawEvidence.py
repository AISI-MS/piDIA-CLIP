"""Vectorized FP32 evidence; support is never reconstructed from appearance."""
import torch
from torch.nn import functional as F
from .RawSupportContract import TIME_NAMES, SUMMARY_NAMES, RELATION_NAMES, EVIDENCE_NAMES, COUNT_NAMES, SUM_NAMES


def ratio(x, n):
    return torch.where(n > 0, x / n.clamp_min(1e-12), torch.zeros_like(x))


def mean(x, mask, dim):
    return ratio(torch.where(mask, x, 0.).sum(dim), mask.sum(dim))


def slog(x):
    return x.sign() * x.abs().log1p()


def moments(p, s, a, q):
    mu = ratio(s, p)
    var = (ratio(q, p) - mu.square()).clamp_min(0)
    # Avoid the undefined sqrt derivative at zero, including empty evidence.
    std = torch.where((p >= 2) & (var > 0), var.clamp_min(1e-12).sqrt(), 0.)
    return mu, ratio(a, p), std, p > 0, p >= 2


def trace_evidence(chrom, rt, valid, data, ppm_scale=10., direct_counts=True):
    with torch.autocast(device_type=chrom.device.type, enabled=False):
        return _trace_evidence(chrom.float(), rt.float(), valid, data, ppm_scale, direct_counts)


def _trace_evidence(chrom, rt, valid, data, scale, direct):
    chrom = chrom.masked_fill(~valid[..., None], 0)
    def ions(name):
        return torch.cat([data[p + '_' + name] for p in ('precursor', 'fragment')], 1)
    def stream(name):
        return torch.cat([data[p + '_' + name][:, None].expand(-1, n)
                          for p, n in (('precursor', 4), ('fragment', 12))], 1)
    counts = [ions(k).float() for k in COUNT_NAMES]
    sums = [ions(k).float() for k in SUM_NAMES]
    acq, known, hit, ppm = counts
    coverage = ions('time_coverage') & valid[..., None]
    signal, matched = ions('raw_has_signal') & valid, ions('has_match') & valid
    span = (rt[:, -1:] - rt[:, :1]).clamp_min(0)
    time = 2 * (rt - (rt[:, :1] + rt[:, -1:]) / 2) / span.clamp_min(1e-6)
    weights = ratio(chrom, chrom.sum(-1, keepdim=True))
    centroid = (weights * time[:, None]).sum(-1)
    width = (weights * (time[:, None] - centroid[..., None]).square()).sum(-1)
    width = torch.where(width > 0, width.clamp_min(1e-12).sqrt(), 0.)
    area = torch.trapezoid(chrom, rt[:, None], dim=-1)
    relative = torch.cat([ratio(area[:, :4], area[:, :4].sum(-1, keepdim=True)),
                          ratio(area[:, 4:], area[:, 4:].sum(-1, keepdim=True))], -1)
    mu, ab, sd, pv, sv = moments(ppm, *sums)
    totals = [v.sum(-1) for v in counts]
    ma, ka, ha, pa = totals
    m, a, s, p_valid, s_valid = moments(pa, *[v.sum(-1) for v in sums])
    channel_values = dict(log_intensity=chrom.log1p(), ion_shape=ratio(chrom, chrom.amax(-1, keepdim=True)),
        time=time[:, None].expand_as(chrom), ppm_mean=slog(mu/scale), ppm_abs_mean=(ab/scale).log1p(),
        ppm_std=(sd/scale).log1p(), hit_rate=ratio(hit, known), ppm_valid=pv,
        time_coverage=coverage, ppm_std_valid=sv,
        **{'log_'+k: v.log1p() if direct else torch.zeros_like(v) for k, v in zip(COUNT_NAMES, counts)})
    summary_values = dict(intensity_mean=chrom.mean(-1), intensity_max=chrom.amax(-1),
        intensity_std=chrom.std(-1, unbiased=False), relative_area=relative, centroid=centroid, width=width,
        log_window_duration=span.log1p().expand_as(area), hit_rate=ratio(ha, ka), hit_rate_valid=ka > 0,
        known_fraction=ratio(ka, ma), raw_has_signal=signal, has_match=matched,
        ppm_mean=slog(m/scale), ppm_abs_mean=(a/scale).log1p(), ppm_std=(s/scale).log1p(),
        ppm_valid=p_valid, ppm_std_valid=s_valid,
        log_median_scan_dt=stream('median_scan_dt').float().log1p(),
        cadence_valid=stream('cadence_valid'), independent_count_valid=stream('independent_count_valid'),
        log_n_contexts=stream('n_contexts').float().log1p(), context_known=stream('context_known'),
        **{'log_n_'+k: v.log1p() if direct else torch.zeros_like(v)
           for k, v in zip(('acq', 'known', 'hit', 'ppm'), totals)})
    # Pair ranges/counts are reduced from original scan/context statistics by the
    # shared record adapter. Empty bins may be interpolated inside known ranges;
    # bins containing explicitly unknown observations cannot enter the prior.
    pair_slot = valid[:, :, None] & valid[:, None, :]
    unknown_bin = (acq > known)
    point_ok = coverage & ~unknown_bin
    pair_time = point_ok[:, :, None] & point_ok[:, None, :]
    grid = rt[:, None, None, :]
    low, high = data['pair_rt_min'].float(), data['pair_rt_max'].float()
    pair_time = pair_time & (grid >= low[..., None]) & (grid <= high[..., None])
    pair_time = pair_time & data['pair_shape_context_valid'][..., None] & pair_slot[..., None]
    points = pair_time.sum(-1)
    xi, xj = chrom[:, :, None, :], chrom[:, None, :, :]
    ci = (xi - mean(xi, pair_time, -1)[..., None]).masked_fill(~pair_time, 0)
    cj = (xj - mean(xj, pair_time, -1)[..., None]).masked_fill(~pair_time, 0)
    vi, vj = ci.square().sum(-1), cj.square().sum(-1)
    shape_valid = (data['pair_shape_context_valid'] & pair_slot & (points >= 3)
                   & (data['pair_distinct_rt_count'] >= 3) & (vi > 1e-12) & (vj > 1e-12)
                   & (high > low) & (span[:, :, None] > 0))
    corr = ((ci * cj).sum(-1) / (vi * vj).clamp_min(1e-24).sqrt()).clamp(-1, 1)
    corr = corr.masked_fill(~shape_valid, 0)
    n = data['pair_shape_count'].float()
    support = (n - 1).clamp_min(0)
    reliability = shape_valid.float() * support / (support + 2.)
    reliability *= ((high-low).clamp_min(0) / span[:, :, None].clamp_min(1e-6)).clamp(0, 1)
    time_pair = time[:, None, None, :].expand_as(pair_time)
    api = time_pair.gather(-1, xi.expand_as(pair_time).masked_fill(~pair_time, -1).argmax(-1, keepdim=True)).squeeze(-1)
    apj = time_pair.gather(-1, xj.expand_as(pair_time).masked_fill(~pair_time, -1).argmax(-1, keepdim=True)).squeeze(-1)
    cen_i = ratio((xi*time_pair*pair_time).sum(-1), (xi*pair_time).sum(-1))
    cen_j = ratio((xj*time_pair*pair_time).sum(-1), (xj*pair_time).sum(-1))
    known_pair, cohit = data['pair_known'].float(), data['pair_cohit'].float()
    cohit_valid = data['pair_cohit_valid'] & pair_slot & (known_pair > 0)
    cohit_rate = ratio(cohit, known_pair).masked_fill(~cohit_valid, 0)
    rel = dict(reliability_times_shape_corr=reliability*corr,
        reliability_times_apex_lag=reliability*(api-apj).abs(),
        reliability_times_centroid_lag=reliability*(cen_i-cen_j).abs(),
        raw_cohit_rate=cohit_rate, shape_reliability=reliability,
        log_raw_cohit_count=cohit.log1p() if direct else torch.zeros_like(cohit),
        log_pair_known_count=known_pair.log1p() if direct else torch.zeros_like(known_pair),
        cohit_rate_valid=cohit_valid, shape_pair_valid=shape_valid, pair_slot_valid=pair_slot)
    return dict(chrom=chrom, time=time, span=span, signal=signal, matched=matched, relative_area=relative,
        ppm_abs_mean=a, ppm_std=s, ppm_valid=p_valid, ppm_std_valid=s_valid, totals=totals,
        known_fraction=ratio(ka, ma), known_valid=ma > 0, pair_slot=pair_slot,
        corr=corr, pair_defined=shape_valid, reliability=reliability, cohit_rate=cohit_rate,
        cohit_valid=cohit_valid, direct_counts=direct,
        channels=torch.stack([channel_values[k].float() for k in TIME_NAMES], 2).masked_fill(~valid[..., None, None], 0),
        summary=torch.stack([summary_values[k].float() for k in SUMMARY_NAMES], -1).masked_fill(~valid[..., None], 0),
        relations=torch.stack([rel[k].float() for k in RELATION_NAMES], -1).masked_fill(~pair_slot[..., None], 0))


def physical_features(encoded, data, use_library):
    ev, valid = encoded['evidence'], encoded['ion_valid']
    frag, pre = valid[:, 4:], valid[:, :4]
    pair = ev['pair_slot'][:, 4:, 4:] & torch.triu(torch.ones(12,12,device=valid.device,dtype=torch.bool),1)
    cross = ev['pair_slot'][:, :4, 4:]
    rel = ev['relations']
    reliable = rel[:, 4:, 4:, 0]
    good = ev['pair_defined'][:, 4:, 4:] & pair
    minimum = reliable.masked_fill(~good, float('inf')).amin((1,2))
    minimum = torch.where(good.any((1,2)), minimum, 0.)
    relative = ev['relative_area'][:, 4:]
    lib_mask = data['fragment_lib_intensity_valid'] & frag if use_library else torch.zeros_like(frag)
    library = data['fragment_lib_intensity'].float().masked_fill(~lib_mask,0) if use_library else torch.zeros_like(relative)
    library = ratio(library, library.sum(-1, keepdim=True))
    observed = relative.masked_fill(~lib_mask, 0)
    observed = ratio(observed, observed.sum(-1, keepdim=True))
    f = dict(fragment_raw_signal_fraction=mean(ev['signal'][:,4:].float(),frag,-1),
        fragment_slot_fraction=frag.float().mean(-1), precursor_raw_signal_fraction=mean(ev['signal'][:,:4].float(),pre,-1),
        fragment_has_match_fraction=mean(ev['matched'][:,4:].float(),frag,-1),
        fragment_known_fraction=mean(ev['known_fraction'][:,4:],frag,-1),
        fragment_known_valid_fraction=mean(ev['known_valid'][:,4:].float(),frag,-1),
        fragment_reliable_correlation=mean(reliable,pair,(1,2)), fragment_min_reliable_correlation=minimum,
        fragment_shape_valid_fraction=mean(good.float(),pair,(1,2)),
        fragment_shape_reliability=mean(ev['reliability'][:,4:,4:],pair,(1,2)),
        fragment_reliable_apex_lag=mean(rel[:,4:,4:,1],pair,(1,2)),
        fragment_reliable_centroid_lag=mean(rel[:,4:,4:,2],pair,(1,2)),
        fragment_cohit_rate=mean(ev['cohit_rate'][:,4:,4:],pair,(1,2)),
        fragment_cohit_valid_fraction=mean(ev['cohit_valid'][:,4:,4:].float(),pair,(1,2)),
        ms1_ms2_reliable_correlation=mean(rel[:,:4,4:,0],cross,(1,2)),
        ms1_ms2_shape_reliability=mean(ev['reliability'][:,:4,4:],cross,(1,2)),
        ms1_ms2_shape_valid_fraction=mean(ev['pair_defined'][:,:4,4:].float(),cross,(1,2)),
        ms1_ms2_effective_cohit_rate=mean(ev['cohit_rate'][:,:4,4:],cross,(1,2)),
        ms1_ms2_cohit_valid_fraction=mean(ev['cohit_valid'][:,:4,4:].float(),cross,(1,2)),
        fragment_abs_ppm=mean(ev['ppm_abs_mean'][:,4:].log1p(),frag & ev['ppm_valid'][:,4:],-1),
        fragment_ppm_std=mean(ev['ppm_std'][:,4:].log1p(),frag & ev['ppm_std_valid'][:,4:],-1),
        fragment_ppm_valid_fraction=mean(ev['ppm_valid'][:,4:].float(),frag,-1),
        fragment_ppm_std_valid_fraction=mean(ev['ppm_std_valid'][:,4:].float(),frag,-1),
        precursor_abs_ppm=mean(ev['ppm_abs_mean'][:,:4].log1p(),pre & ev['ppm_valid'][:,:4],-1),
        precursor_ppm_valid_fraction=mean(ev['ppm_valid'][:,:4].float(),pre,-1),
        precursor_ppm_std_valid_fraction=mean(ev['ppm_std_valid'][:,:4].float(),pre,-1),
        library_cosine=F.cosine_similarity(library,observed,dim=-1,eps=1e-8),
        library_l1=(library-observed).abs().sum(-1), library_coverage=mean(lib_mask.float(),frag,-1),
        library_evidence_coverage=(library*ev['signal'][:,4:]).sum(-1), window_log_duration=ev['span'].squeeze(-1).log1p())
    for name, v in zip(('log_n_acq','log_n_known','log_n_hit','log_n_ppm'),ev['totals']):
        f[name] = v.sum(-1).log1p() if ev['direct_counts'] else torch.zeros_like(v[:,0])
    local = torch.stack((library,observed,(library-observed).abs(),lib_mask.float()),-1)
    return torch.stack([f[k] for k in EVIDENCE_NAMES],-1), F.pad(local,(0,0,4,0))
