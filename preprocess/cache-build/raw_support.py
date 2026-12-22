"""Versioned, NumPy-only raw evidence shared by offline and inference adapters.

All statistics precede interpolation; all intermediate arithmetic is float64.
No labels, q-values or source identifiers enter the numerical features.
"""
from collections import Counter
import math
import numbers
import hashlib
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

VERSION = "xicv8-rawsupport-v1"
# This salt is part of the historical peptide-to-split mapping.
SPLIT_SALT = "diann2-v4-trans-2025"
COUNTS = ("acq_count", "known_count", "hit_count", "ppm_count")
SUMS = ("ppm_sum", "ppm_abs_sum", "ppm_sq_sum")


class RejectRecord(ValueError):
    def __init__(self, reason, detail):
        super().__init__(detail)
        self.reason = reason


def validate_sigma(value, name="Database.smooth_sigma"):
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be a finite number >= 0; 0 disables smoothing")
    return float(value)


def contract_from_args(args):
    for section, key in (("RawSupport", "enabled"), ("XICv8", "enabled"),
                         ("Database", "fragment_library_intensity")):
        if args.get_config(section, key, True) is not True:
            raise ValueError(f"v3.3 requires {section}.{key} to be true")
    t, n = args.get_config("Model", "rt_dim"), args.get_config("Model", "ion_num")
    if (t, n) != (12, 12):
        raise ValueError("RawSupport v1 freezes RT_dim=12, ion_num=12")
    version = args.get_config("RawSupport", "version", VERSION)
    if version != VERSION:
        raise ValueError(f"RawSupport.version must be {VERSION}")
    tau = args.get_config("RawSupport", "cross_level.tau_seconds", 1.0)
    if isinstance(tau, bool) or not isinstance(tau, (int, float)) or not np.isfinite(tau) or tau <= 0:
        raise ValueError("cross_level.tau_seconds must be finite and positive")
    cross = args.get_config("RawSupport", "cross_level.enabled", True)
    if not isinstance(cross, bool):
        raise ValueError("cross_level.enabled must be boolean")
    extra = args.get_config("RawSupport", "scan_identity_extra_fields", {"pre": [], "frag": []})
    if set(extra) != {"pre", "frag"} or any(not isinstance(v, list) or any(not isinstance(x, str) for x in v) for v in extra.values()):
        raise ValueError("scan_identity_extra_fields requires pre/frag string lists")
    return dict(version=VERSION, rt_dim=t, precursor_slots=4, fragment_slots=n,
        ion_selection="source order, first 4/12, right zero padding; one mapping for all ion fields",
        slot_valid="finite theoretical mz > 0; independent of acquired signal",
        rt_unit="second", grid="linspace of valid deduplicated MS1/MS2 union",
        binning="midpoints; ties right; zero span -> bin T//2; outside grid is error",
        intensity=dict(sigma=validate_sigma(args.get_config("Database", "smooth_sigma", 2.0)), smooth=bool(args.get_config("Database", "preprocess_smooth", True)),
                       boundary="nearest", extrapolation="endpoint appearance only",
                       normalization="per MS level max + 1e-5 after selection", same_rt="mean distinct scans for appearance only"),
        ppm="signed matched finite raw moments only; no interpolation/smoothing; population std",
        match="true/false/null; null unknown; no inference from intensity or ppm",
        scan_identity="project/file/source namespace + MS level + scan_id + configured extra axes",
        scan_identity_extra_fields=extra, dedup="exact RT/context/selected intensity/PPM/match equality; equal NaNs",
        context="MS1; MS2 exact float64 valid isolation bounds; unknown group is not comparable",
        cross_level=dict(enabled=cross, tau_source="fixed_config_seconds", tau_seconds=float(tau),
                         mapping="previous; aligned raw scan axes; delta checked against RT", missing="invalidate, never guess",
                         weight="exp(-delta/tau); cap sum at 1 per unique MS1 across all contexts"),
        float32=dict(rtol=1e-6, atol=1e-6), invalid_intensity="reject_record_and_audit",
        source_id="sha256(project_id,file_id,source basename,zero-based row); audit only",
        schema="fixed-size arrays; typed variable per-context structs; no processed PPM arrays")


def _missing(v):
    return v is None or (isinstance(v, (float, np.floating)) and np.isnan(v))


def _axis(raw, name, length, default=None):
    v = raw.get(name)
    if v is None:
        return [default] * length
    v = list(v)
    if len(v) != length:
        raise RejectRecord("axis_mismatch", f"{name}: {len(v)} != {length}")
    return v


def _level(raw, prefix, slots, contract, audit):
    rt_value = raw[prefix + "_RT"]
    rt = np.asarray([] if rt_value is None else rt_value, np.float64)
    mz = np.asarray(raw[prefix + "_mz"], np.float64)
    if rt.ndim != 1 or mz.ndim != 1:
        raise RejectRecord("axis_mismatch", prefix + " RT/mz must be vectors")
    n, s = len(mz), len(rt)
    if np.any(~np.isfinite(mz)) or np.any(mz < 0):
        raise RejectRecord("invalid_mz", prefix)
    chrom_value, ppm_value = raw[prefix + "_chrom"], raw[prefix + "_ppm"]
    chrom = np.full((n, s), np.nan) if chrom_value is None else np.asarray([list(x) for x in chrom_value], np.float64)
    ppm = np.full((n, s), np.nan) if ppm_value is None else np.asarray([list(x) for x in ppm_value], np.float64)
    if n == 0 and chrom.size == ppm.size == 0:
        chrom, ppm = chrom.reshape(0, s), ppm.reshape(0, s)
    if chrom.shape != (n, s) or ppm.shape != (n, s):
        raise RejectRecord("axis_mismatch", prefix + " chrom/ppm must align with mz/RT")
    matches = raw.get(prefix + "_match_valid")
    if matches is None:
        matches = np.full((n, s), None, object)
    else:
        matches = np.asarray([[None] * s if row is None else list(row) for row in matches], object)
    if matches.shape != (n, s):
        raise RejectRecord("axis_mismatch", prefix + " match")
    known, hit = np.zeros((n, s), bool), np.zeros((n, s), bool)
    for ix, val in np.ndenumerate(matches):
        if _missing(val):
            continue
        if not isinstance(val, (bool, np.bool_)):
            raise RejectRecord("invalid_match", prefix + " requires bool/null")
        known[ix], hit[ix] = True, bool(val)
    # The same first-N mapping is used by appearance, evidence and annotations.
    take = min(n, slots)
    out_mz = np.zeros(slots, np.float64)
    out_mz[:take] = mz[:take]
    arrays = []
    for a in (chrom, ppm, known, hit):
        padded = np.zeros((slots, s), a.dtype)
        padded[:take] = a[:take]
        arrays.append(padded)
    chrom, ppm, known, hit = arrays
    slot = out_mz > 0
    valid = np.isfinite(rt)
    pair_valid = _axis(raw, "ms1_pair_valid", s, False) if prefix == "pre" else [True] * s
    if prefix == "pre":
        if any(not _missing(v) and not isinstance(v, (bool, np.bool_)) for v in pair_valid):
            raise RejectRecord("invalid_pair_flag", "ms1_pair_valid requires bool/null")
        valid &= np.array([isinstance(v, (bool, np.bool_)) and bool(v) for v in pair_valid], dtype=bool)
    audit[prefix + "_invalid_scans"] = int((~valid).sum())
    if np.any(~np.isfinite(chrom[slot][:, valid])) or np.any(chrom[slot][:, valid] < 0):
        raise RejectRecord("invalid_intensity", prefix + " real acquired slot is negative/nonfinite")
    ids = _axis(raw, prefix + "_scan_id", s)
    extra = [_axis(raw, name, s) for name in contract["scan_identity_extra_fields"][prefix]]
    identities = [None if _missing(sid) or any(_missing(a[j]) for a in extra)
                  else json.dumps([sid] + [a[j] for a in extra], default=lambda x: x.item(), separators=(",", ":"))
                  for j, sid in enumerate(ids)]
    contexts = [("MS1",)] * s
    context_signatures = contexts
    if prefix == "frag":
        lo, hi = (_axis(raw, "frag_isolation_" + side + "_mz", s) for side in ("lower", "upper"))
        contexts = [(float(a), float(b)) if not _missing(a) and not _missing(b)
                    and np.isfinite(a) and np.isfinite(b) and a < b else None for a, b in zip(lo, hi)]
        context_signatures = [(None if _missing(a) else float(a), None if _missing(b) else float(b)) for a, b in zip(lo, hi)]
    seen, keep, original_to_unique = {}, [], {}
    for j in np.flatnonzero(valid):
        sid = identities[j]
        if sid is not None and sid in seen:
            prior = seen[sid]
            same = rt[j] == rt[prior] and context_signatures[j] == context_signatures[prior]
            same &= all(np.array_equal(a[slot, j], a[slot, prior], equal_nan=True) for a in (chrom, ppm, known, hit))
            if not same:
                raise RejectRecord("conflicting_duplicate_scan", prefix + ": " + sid)
            original_to_unique[int(j)] = prior
        else:
            if sid is not None:
                seen[sid] = int(j)
            keep.append(int(j))
            original_to_unique[int(j)] = int(j)
    keep.sort(key=lambda j: (rt[j], j))
    positions = {j: i for i, j in enumerate(keep)}
    original_to_unique = {j: positions[k] for j, k in original_to_unique.items()}
    audit[prefix + "_deduplicated_scans"] = int(valid.sum()) - len(keep)
    audit[prefix + "_unknown_scan_ids"] = sum(identities[j] is None for j in keep)
    audit[prefix + "_unknown_context_scans"] = sum(contexts[j] is None for j in keep)
    audit[prefix + "_nonfinite_matched_ppm"] = int((hit[:, keep] & slot[:, None] & ~np.isfinite(ppm[:, keep])).sum())
    return dict(rt=rt[keep], mz=out_mz, slot=slot, chrom=chrom[:, keep], ppm=ppm[:, keep],
                known=known[:, keep] & slot[:, None], hit=hit[:, keep] & slot[:, None],
                ids=[identities[j] for j in keep], contexts=[contexts[j] for j in keep],
                original_to_unique=original_to_unique, raw_size=s)


def normalize_raw_record(raw, contract):
    audit = Counter()
    levels = {p: _level(raw, p, n, contract, audit) for p, n in (("pre", 4), ("frag", 12))}
    times = np.concatenate([v["rt"] for v in levels.values()])
    if not len(times):
        raise RejectRecord("no_usable_time", "Neither MS level has usable acquisition times")
    identity = [raw.get("project_id"), raw.get("file_id"), raw.get("_source_file"), raw.get("_source_record_id")]
    if any(v is None or v == "" for v in identity):
        raise ValueError("Stable audit identity requires project_id/file_id/_source_file/_source_record_id")
    sample_id = hashlib.sha256(json.dumps(identity, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    return dict(levels=levels, raw=raw, sample_id=sample_id,
                grid=np.linspace(times.min(), times.max(), contract["rt_dim"])), dict(audit)


def _pair_stats(level, cols, comparable):
    n = len(level["slot"])
    a = np.broadcast_to(level["slot"][:, None], (n, int(cols.sum()))).astype(np.int64)
    k, h = (level[x][:, cols].astype(np.int64) for x in ("known", "hit"))
    if not comparable:
        a, k, h = (np.zeros_like(x) for x in (a, k, h))
    result = dict(pair_acq_count=a @ a.T, pair_known_count=k @ k.T,
                  raw_cohit_count=h @ h.T, hit_i_with_j_known=h @ k.T)
    distinct = np.zeros((n, n), np.int32)
    low, high = np.zeros((n, n)), np.zeros((n, n))
    rt = level["rt"][cols]
    for i in range(n):
        for j in range(i, n):
            times = np.unique(rt[(k[i] > 0) & (k[j] > 0)])
            distinct[i, j] = distinct[j, i] = len(times)
            if len(times):
                low[i, j] = low[j, i] = times[0]
                high[i, j] = high[j, i] = times[-1]
    result.update(pair_distinct_rt_count=distinct, pair_rt_min=low, pair_rt_max=high,
                  pair_span_valid=distinct > 1)
    return result


def _support_level(level, grid):
    rt, slot = level["rt"], level["slot"]
    n, t = len(slot), len(grid)
    if len(rt) and (rt.min() < grid[0] or rt.max() > grid[-1]):
        raise ValueError("Raw scan outside shared grid")
    bins = np.full(len(rt), t // 2, int) if grid[0] == grid[-1] else np.searchsorted((grid[:-1] + grid[1:]) / 2, rt, side="right")
    acq = np.broadcast_to(slot[:, None], (n, len(rt)))
    mass = level["hit"] & np.isfinite(level["ppm"])
    out = {}
    for name, mask in zip(COUNTS, (acq, level["known"], level["hit"], mass)):
        values = np.zeros((n, t), np.int64)
        np.add.at(values, (slice(None), bins), mask.astype(np.int64))
        if values.max(initial=0) > np.iinfo(np.int32).max:
            raise ValueError("Count overflow")
        out[name] = values.astype(np.int32)
    ppm = np.where(mass, level["ppm"], 0.)
    for name, a in zip(SUMS, (ppm, np.abs(ppm), ppm ** 2)):
        values = np.zeros((n, t), np.float64)
        np.add.at(values, (slice(None), bins), a)
        out[name] = values
    contexts = list(dict.fromkeys(level["contexts"]))
    streams = []
    independent = bool(len(rt)) and all(v is not None for v in level["ids"])
    for context in contexts:
        cols = np.array([v == context for v in level["contexts"]])
        valid = context is not None
        streams.append(dict(context_known=valid, n_scans=int(cols.sum()),
            independent_count_valid=all(level["ids"][j] is not None for j in np.flatnonzero(cols)),
            **_pair_stats(level, cols, valid)))
    known = bool(contexts) and all(v is not None for v in contexts)
    # Only one known, independently counted context can supply shape/cadence.
    # No per-context summary or unused RT bounds are materialized.
    diffs = np.diff(np.unique(rt)) if independent and known and len(contexts) == 1 else np.empty(0)
    cadence = bool(len(diffs))
    out.update(time_coverage=(slot[:, None] & ((grid >= rt.min()) & (grid <= rt.max()))[None, :]) if len(rt) else np.zeros((n, t), bool),
               raw_has_signal=((level["chrom"] > 0) & acq).any(1), has_match=level["hit"].any(1),
               independent_count_valid=independent, n_contexts=len(contexts), context_known=known,
               acquisition_valid=bool(len(rt)), streams=streams,
               cadence_valid=cadence, median_scan_dt=float(np.median(diffs)) if cadence else 0.,
               shape_context_valid=cadence)
    return out


def _cross_support(canonical, contract):
    raw, levels = canonical["raw"], canonical["levels"]
    pre, frag = levels["pre"], levels["frag"]
    pairs = {}
    cfg = contract["cross_level"]
    if (cfg["enabled"] and raw.get("ms1_pairing") == "previous"
            and pre["raw_size"] == frag["raw_size"] and raw.get("ms1_ms2_delta_rt_sec") is not None):
        deltas = _axis(raw, "ms1_ms2_delta_rt_sec", frag["raw_size"])
        for j, b in frag["original_to_unique"].items():
            a = pre["original_to_unique"].get(j)
            if a is None or pre["ids"][a] is None or frag["ids"][b] is None or frag["contexts"][b] is None:
                continue
            delta = float(frag["rt"][b] - pre["rt"][a])
            if _missing(deltas[j]) or not np.isfinite(deltas[j]) or delta < 0:
                continue
            if not np.isclose(deltas[j], delta, rtol=1e-6, atol=1e-6):
                raise RejectRecord("pair_delta_conflict", "stored delta disagrees with previous RT")
            if any(k[1] == b and k[0] != a for k in pairs):
                raise RejectRecord("pair_mapping_conflict", "one MS2 maps to different MS1 scans")
            pairs[a, b] = delta
    totals = Counter()
    for (a, b), delta in pairs.items():
        totals[a] += float(np.exp(-delta / cfg["tau_seconds"]))
    contexts = list(dict.fromkeys(frag["contexts"]))
    streams = []
    for context in contexts:
        selected = [(a, b, d) for (a, b), d in pairs.items() if frag["contexts"][b] == context]
        if not selected:
            continue
        matrices = {k: np.zeros((4, 12), np.float64) for k in
                    ("effective_pair_acq", "effective_pair_known", "effective_cohit", "effective_pre_hit_frag_known", "effective_frag_hit_pre_known")}
        weight_sum = 0.
        for a, b, delta in selected:
            w = np.exp(-delta / cfg["tau_seconds"]) / max(1., totals[a])
            masks = ((pre["slot"], frag["slot"]), (pre["known"][:, a], frag["known"][:, b]),
                     (pre["hit"][:, a], frag["hit"][:, b]), (pre["hit"][:, a], frag["known"][:, b]),
                     (pre["known"][:, a], frag["hit"][:, b]))
            for name, (x, y) in zip(matrices, masks):
                matrices[name] += w * np.outer(x, y)
            weight_sum += w
        # Pair-specific time support uses BOTH-known observations, not co-hit only.
        temporal = {k: np.zeros((4, 12), np.int32) for k in
                    ("pair_unique_ms1_count", "pair_unique_ms2_count", "pair_pre_distinct_rt_count", "pair_frag_distinct_rt_count")}
        temporal.update({k: np.zeros((4, 12), np.float64) for k in
                         ("pair_pre_rt_min", "pair_pre_rt_max", "pair_frag_rt_min", "pair_frag_rt_max")})
        for i in range(4):
            for j in range(12):
                known_pairs = [(a, b) for a, b, _ in selected if pre["known"][i, a] and frag["known"][j, b]]
                if not known_pairs:
                    continue
                for label, lv, ix in (("pre", pre, 0), ("frag", frag, 1)):
                    scans = {p[ix] for p in known_pairs}
                    times = np.unique([lv["rt"][x] for x in scans])
                    temporal["pair_unique_" + ("ms1" if label == "pre" else "ms2") + "_count"][i, j] = len(scans)
                    temporal["pair_"+label+"_distinct_rt_count"][i, j] = len(times)
                    temporal["pair_"+label+"_rt_min"][i, j] = times[0]
                    temporal["pair_"+label+"_rt_max"][i, j] = times[-1]
        temporal["pair_span_valid"] = (temporal["pair_pre_distinct_rt_count"] > 1) & (temporal["pair_frag_distinct_rt_count"] > 1)
        streams.append(dict(relation_valid=True, unique_ms1_count=len(set(a for a, _, _ in selected)),
                            effective_weight_sum=weight_sum, **matrices, **temporal))
    return dict(streams=streams, valid=bool(streams)), pairs


def build_raw_support(canonical_record, grid, contract):
    grid = np.asarray(grid, np.float64)
    if grid.shape != (contract["rt_dim"],) or not np.isfinite(grid).all() or not (np.all(np.diff(grid) > 0) or np.all(grid == grid[0])):
        raise ValueError("Invalid shared grid")
    levels = {p: _support_level(v, grid) for p, v in canonical_record["levels"].items()}
    cross, pairs = _cross_support(canonical_record, contract)
    return dict(levels=levels, cross=cross, cross_pairs=pairs, grid=grid)


def ppm_moments(count, total, absolute, square):
    count, total, absolute, square = (np.asarray(x) for x in (count, total, absolute, square))
    den = np.maximum(count, 1)
    mean = total / den
    return dict(ppm_mean=mean, ppm_abs_mean=absolute / den,
                ppm_std=np.sqrt(np.maximum(square / den - mean ** 2, 0)),
                ppm_valid=count > 0, ppm_std_valid=count >= 2)


def build_model_record(canonical_record, support, contract):
    """Numerical input only. Caller adds peptide/annotation/label metadata."""
    result = dict(sample_id=canonical_record["sample_id"], cross_level_streams=support["cross"]["streams"],
                  cross_level_valid=support["cross"]["valid"])
    grid = support["grid"]
    for p, name in (("pre", "precursor"), ("frag", "fragment")):
        level = canonical_record["levels"][p]
        rt, chrom = level["rt"], level["chrom"]
        appearance = np.zeros((len(level["slot"]), len(grid)), np.float64)
        if len(rt):
            unique, inverse, counts = np.unique(rt, return_inverse=True, return_counts=True)
            accumulated = np.zeros((len(level["slot"]), len(unique)))
            np.add.at(accumulated, (slice(None), inverse), chrom)
            mean = accumulated / counts
            appearance = np.array([np.interp(grid, unique, y) for y in mean])
            settings = contract["intensity"]
            if settings["smooth"] and settings["sigma"] > 0:
                appearance = gaussian_filter1d(appearance, settings["sigma"], axis=1, mode="nearest")
            appearance[~level["slot"]] = 0.
            appearance /= appearance.max(initial=0) + 1e-5
        result.update({name + "_chrom": appearance, name + "_mz": level["mz"],
                       name + "_RT": grid, name + "_valid": level["slot"]})
        result.update({name + "_" + k: v for k, v in support["levels"][p].items()})
    return result


def process_raw_record(raw, contract):
    canonical, audit = normalize_raw_record(raw, contract)
    support = build_raw_support(canonical, canonical["grid"], contract)
    model = build_model_record(canonical, support, contract)
    # Sidecar has identity and mapping; none of this is a numerical model feature.
    audit.update(sample_id=canonical["sample_id"], source_file=raw["_source_file"], source_record_id=int(raw["_source_record_id"]),
                 status="accepted", scans={p: dict(ids=v["ids"], rt=v["rt"].tolist(), contexts=v["contexts"])
                                           for p, v in canonical["levels"].items()},
                 cross_pairs=[dict(pre=a, frag=b, delta_rt=d) for (a, b), d in support["cross_pairs"].items()])
    return model, audit


def inference_adapter(raw, contract):
    """Public inference entry; uses exactly the cache numerical transformation."""
    return process_raw_record(raw, contract)[0]
