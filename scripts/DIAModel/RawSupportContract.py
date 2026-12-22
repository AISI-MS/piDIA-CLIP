"""Fixed feature semantics and compatibility metadata for v3.3 checkpoints."""
ARCHITECTURE = 'evidence_diaclip_raw_support_v3_3'
VERSION = 'xicv8-rawsupport-v1'
TIME_NAMES = (
    'log_intensity', 'ion_shape', 'time', 'ppm_mean', 'ppm_abs_mean', 'ppm_std',
    'log_acq_count', 'log_known_count', 'log_hit_count', 'log_ppm_count',
    'hit_rate', 'ppm_valid', 'time_coverage', 'ppm_std_valid',
)
SUMMARY_NAMES = (
    'intensity_mean', 'intensity_max', 'intensity_std', 'relative_area', 'centroid',
    'width', 'log_window_duration', 'hit_rate', 'hit_rate_valid', 'known_fraction',
    'raw_has_signal', 'has_match', 'log_n_acq', 'log_n_known', 'log_n_hit', 'log_n_ppm',
    'ppm_mean', 'ppm_abs_mean', 'ppm_std', 'ppm_valid', 'log_median_scan_dt',
    'cadence_valid', 'independent_count_valid', 'log_n_contexts', 'context_known', 'ppm_std_valid',
)
RELATION_NAMES = (
    'reliability_times_shape_corr', 'reliability_times_apex_lag',
    'reliability_times_centroid_lag', 'raw_cohit_rate', 'shape_reliability',
    'log_raw_cohit_count', 'log_pair_known_count', 'cohit_rate_valid',
    'shape_pair_valid', 'pair_slot_valid',
)
EVIDENCE_NAMES = (
    'fragment_raw_signal_fraction', 'fragment_slot_fraction', 'precursor_raw_signal_fraction',
    'fragment_has_match_fraction', 'fragment_known_fraction', 'fragment_known_valid_fraction',
    'fragment_reliable_correlation', 'fragment_min_reliable_correlation', 'fragment_shape_valid_fraction',
    'fragment_shape_reliability', 'fragment_reliable_apex_lag', 'fragment_reliable_centroid_lag',
    'fragment_cohit_rate', 'fragment_cohit_valid_fraction', 'ms1_ms2_reliable_correlation',
    'ms1_ms2_shape_reliability', 'ms1_ms2_shape_valid_fraction', 'ms1_ms2_effective_cohit_rate',
    'ms1_ms2_cohit_valid_fraction', 'fragment_abs_ppm', 'fragment_ppm_std',
    'fragment_ppm_valid_fraction', 'fragment_ppm_std_valid_fraction', 'precursor_abs_ppm',
    'precursor_ppm_valid_fraction', 'precursor_ppm_std_valid_fraction',
    'library_cosine', 'library_l1', 'library_coverage', 'library_evidence_coverage',
    'window_log_duration', 'log_n_acq', 'log_n_known', 'log_n_hit', 'log_n_ppm',
)
COUNT_NAMES = ('acq_count', 'known_count', 'hit_count', 'ppm_count')
SUM_NAMES = ('ppm_sum', 'ppm_abs_sum', 'ppm_sq_sum')
FEATURE_CONTRACT = dict(version='v33-features-14-26-v1', time_names=list(TIME_NAMES),
    summary_names=list(SUMMARY_NAMES), relation_names=list(RELATION_NAMES),
    physical_names=list(EVIDENCE_NAMES), std_validity='explicit_time_and_summary',
    time_dim=14, summary_dim=26, relation_dim=10, physical_dim=len(EVIDENCE_NAMES))


SHAPE_RELIABILITY = dict(
    kappa=2.0, min_distinct_rt=3, min_grid_points=3, variance_epsilon=1e-12,
    coverage='pair_raw_span_over_window', count='min_pair_known_directional_hits',
    mixed_context='disable_shape',
)


def validate_model_config(args):
    if args.get_config('Model', 'architecture', ARCHITECTURE) != ARCHITECTURE:
        raise ValueError('Incompatible architecture in legacy model configuration')
    if args.get_config('Model', 'feature_contract') != FEATURE_CONTRACT:
        raise ValueError('v3.3 feature names/order/dimensions differ from frozen contract')
    contract = args.get_config('Model', 'raw_support_contract')
    if not isinstance(contract, dict) or contract.get('version') != VERSION:
        raise ValueError('Complete raw_support_contract required in Model')
    if (args.get_config('Model', 'rt_dim'), args.get_config('Model', 'ion_num')) != (12, 12):
        raise ValueError('v3.3 requires 4 MS1 + 12 MS2, RT=12')
    if not isinstance(args.get_config('Model', 'direct_count_features'), bool):
        raise ValueError('direct_count_features must be explicit boolean')
    if args.get_config('Model', 'shape_reliability') != SHAPE_RELIABILITY:
        raise ValueError('Unknown shape reliability contract; version changes require explicit implementation')
