"""Advanced project parameters. Preserve the short profiles and legacy CLI defaults."""
import math
import re
from pathlib import Path
import yaml

DEFAULTS = Path(__file__).resolve().parent / 'defaults'
MODEL_CONFIG = DEFAULTS / 'model.yaml'
MBR_CONFIG = DEFAULTS / 'mbr.yaml'
XIC_WEIGHTS = ('max_abs_ppm', 'full_weight_cycles', 'zero_weight_cycles')
RESPONSE = ('min_runs_per_fragment', 'min_fragments', 'response_iterations',
            'mad_offset_log2', 'robust_iterations', 'robust_scale_log2')
RESCUE = ('candidate_q', 'candidate_upper_inclusive', 'min_other_direct_runs', 'rt_tolerance_min')
CALIBRATION = ('folds', 'min_training_anchors', 'min_stable_anchors', 'intensity_bins',
               'rt_bins', 'min_bin_anchors', 'shrinkage', 'max_local_abs_log2')


def pick(mapping, keys):
    return {k: mapping[k] for k in keys}


def defaults():
    base = yaml.safe_load(MODEL_CONFIG.read_text())
    mbr = yaml.safe_load(MBR_CONFIG.read_text())
    return dict(
        General=dict(seed=base['General']['seed']),
        Loader=dict(read_batch_size=base['Database']['read_batch_size'], prefetch_factor=1,
                    pin_memory=False, validation_raw_limit=None),
        Input=dict(missing_library=base['Input']['missing_library']),
        Validation=dict(training_config_path=None),
        Cache=dict(project_id=None, raw_cache_dir=None, parent_cache_dir=None),
        DIA_NN=dict(threads=None, unimod4=True, rt_profiling=True, matrices=True,
                    qvalue=1., out_lib_qvalue=1.),
        FASTA=dict(cut='K*,R*', missed_cleavages=1, min_pep_len=7, max_pep_len=30,
                   min_pr_mz=300., max_pr_mz=1800., min_pr_charge=1, max_pr_charge=4,
                   min_fr_mz=200., max_fr_mz=1800.),
        XIC=pick(base['XIC Parameter'], ('ppm_tolerance','rt_bin_size','ms1_max_gap_sec')),
        Infer=dict(dtype='float32'),
        Library=dict(anchor_q=None, min_common_anchors=1001, max_abs_median=2., max_p95_absolute=10.),
        Refinement=dict(**pick(base['Refinement'], ('folds','calibration_threads','calibration_workers','C_grid',
            'min_global_per_class','min_stratum_per_class','sibling_pep_threshold','lambda_primary')),
            operating_points=[.001,.005,.01,.02,.05]),
        Protein=dict(fdr=.01, q_mode='auto', query_manifest=None,
                     contaminant_regex='CON__|contam', top_k=3, iqr_multiplier=1.5, mad_multiplier=3.5),
        MBR=dict(
            Quantification=dict(workers=None, direct_q=None, top_k=base['Infer']['quant_topk'],
                minimum_positive_areas=1, **pick(mbr['xic'], XIC_WEIGHTS), **pick(mbr['quantification'], RESPONSE)),
            Calibration=pick(mbr['calibration'], CALIBRATION),
            Rescue=pick(mbr['rescue'], RESCUE)))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def number(v):
    return type(v) in (int, float) and math.isfinite(v)


def parameter_groups(details):
    for section, fields in details.items():
        if section == 'MBR':
            for name, group in fields.items():
                yield f'MBR.{name}', group
        else:
            yield section, fields


def resolve_details(a, path):
    d = defaults()
    groups = dict(parameter_groups(d))
    for section, fields in parameter_groups(a.details):
        groups[section].update(fields)
    mbr = d['MBR']
    rescue = mbr['Rescue']
    if hasattr(a, 'mbr_candidate_q'):  # CLI overrides or legacy flat YAML
        rescue['candidate_q'] = a.mbr_candidate_q
    training = d['Validation']['training_config_path']
    if training is not None:
        check(isinstance(training, str) and training.strip(), 'Expected Validation.training_config_path or null')
        training = (path.parent / Path(training).expanduser()).resolve()
        check(training.is_file(), f'Missing training configuration: {training}')
        d['Validation']['training_config_path'] = str(training)
    cache = d['Cache']
    for key in cache:
        v = cache[key]
        if v is not None:
            check(isinstance(v, str) and v.strip(), f'Cache.{key} must be a nonempty string or null')
            if key.endswith('_dir'):
                cache[key] = str((path.parent / Path(v).expanduser()).resolve())
    if cache['project_id'] is None:
        cache['project_id'] = a.out.name
    for key in ('raw_cache_dir','parent_cache_dir'):
        if cache[key] and Path(cache[key]).is_relative_to(a.out):
            # An in-output cache in an old configuration must stay transient.
            cache[key] = None
    q, lib, nn = mbr['Quantification'], d['Library'], d['DIA_NN']
    for section, key, fallback in [(q,'direct_q',a.fdr), (q,'workers',max(1,a.workers)),
                                    (lib,'anchor_q',min(.01,a.library_q)), (nn,'threads',a.threads)]:
        if section[key] is None:
            section[key] = fallback
    ref, cal, fasta = d['Refinement'], mbr['Calibration'], d['FASTA']
    pg = d['Protein']
    check(pg['q_mode'] in ('auto', 'exploratory'), 'Protein.q_mode must be auto or exploratory')
    check(number(pg['fdr']) and 0 < pg['fdr'] <= 1, 'Protein.fdr must be in (0,1]')
    check(type(pg['top_k']) is int and pg['top_k'] >= 0, 'Protein.top_k must be a non-negative integer')
    for key in ('iqr_multiplier', 'mad_multiplier'):
        check(number(pg[key]) and pg[key] >= 0, f'Protein.{key} must be non-negative')
    check(isinstance(pg['contaminant_regex'], str) and pg['contaminant_regex'].strip(),
          'Protein.contaminant_regex requires a pattern')
    try:
        re.compile(pg['contaminant_regex'], re.I)
    except re.error as exc:
        raise ValueError(f'Invalid Protein.contaminant_regex: {exc}') from exc
    manifest = pg['query_manifest']
    if manifest is not None:
        check(isinstance(manifest, str) and manifest.strip(), 'Protein.query_manifest must be a path or null')
        manifest = (path.parent / Path(manifest).expanduser()).resolve()
        check(manifest.is_file(), f'Missing Protein.query_manifest: {manifest}')
        pg['query_manifest'] = str(manifest)
    # Validate by field name and expected type, including YAML's bool-as-int edge case.
    zero = {'calibration_workers','seed','missed_cleavages','ms1_max_gap_sec','lambda_primary','full_weight_cycles',
            'rt_tolerance_min','max_local_abs_log2'}
    decimals = {'qvalue','out_lib_qvalue','min_pr_mz','max_pr_mz','min_fr_mz','max_fr_mz',
                'ppm_tolerance','rt_bin_size','ms1_max_gap_sec','anchor_q','max_abs_median',
                'max_p95_absolute','sibling_pep_threshold','lambda_primary','direct_q','max_abs_ppm',
                'full_weight_cycles','zero_weight_cycles','mad_offset_log2','robust_scale_log2',
                'max_local_abs_log2','rt_tolerance_min','candidate_q'}
    for section, items in groups.items():
        if section in ('Cache','Validation','Protein'):
            continue
        for key, v in items.items():
            label = f'{section}.{key}'
            if key in ('unimod4','rt_profiling','matrices','pin_memory','candidate_upper_inclusive'):
                check(type(v) is bool, label+' must be true or false')
            elif key in ('cut','missing_library','dtype'):
                check(isinstance(v,str) and v.strip() and not v.startswith('-'), label+' requires a value')
            elif key in ('C_grid','operating_points'):
                check(isinstance(v,list) and v and all(number(x) and x>0 for x in v)
                      and len(set(v))==len(v), label+' requires distinct positive numbers')
            elif key == 'validation_raw_limit' and v is None:
                continue
            else:
                check(number(v) and (key in decimals or type(v) is int) and
                      (v>=0 if key in zero else v>0), label+' has invalid type or range')
    check(d['General']['seed'] < 2**32, 'General.seed must fit uint32')
    check(d['Input']['missing_library'] in ('error','exclude'), 'Invalid Input.missing_library')
    check(d['Infer']['dtype']=='float32' or (a.use_cuda and d['Infer']['dtype']=='float16'),
          'Infer.dtype must be float32 or CUDA float16')
    for suffix in ('pep_len','pr_mz','pr_charge','fr_mz'):
        check(fasta['min_'+suffix]<=fasta['max_'+suffix], 'FASTA range reversed: '+suffix)
    check(max(nn['qvalue'],nn['out_lib_qvalue'],q['direct_q'],ref['sibling_pep_threshold'],
              *ref['operating_points'])<=1, 'q and PEP thresholds cannot exceed 1')
    check(lib['anchor_q']<=a.library_q, 'Library.anchor_q must not exceed Search.library_q')
    check(ref['folds']>=4 and ref['min_stratum_per_class']>=ref['min_global_per_class'],
          'Refinement needs >= 4 folds and min_stratum_per_class >= min_global_per_class')
    check(cal['folds']>=2, 'MBR.Calibration.folds must be >= 2')
    check(q['max_abs_ppm']<=d['XIC']['ppm_tolerance'], 'MBR.Quantification.max_abs_ppm exceeds XIC.ppm_tolerance')
    check(q['full_weight_cycles']<q['zero_weight_cycles'], 'Invalid MBR.Quantification weighting window')
    check(max(q['min_fragments'], q['minimum_positive_areas'])<=q['top_k']<=12,
          'MBR.Quantification.top_k must cover both minimum counts and be <= 12')
    check(rescue['candidate_q'] <= 1, 'MBR.Rescue.candidate_q must be in (0, 1]')
    check(not a.mbr or q['direct_q'] < rescue['candidate_q'],
          'MBR.Quantification.direct_q must be less than MBR.Rescue.candidate_q when MBR is enabled')
    return d
