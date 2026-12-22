"""Project YAML with paths relative to the configuration file."""
import argparse
from pathlib import Path

import yaml
from CandidatePolicy import POLICIES
from details import MODEL_CONFIG, defaults, resolve_details

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'config'
DEFAULT = CONFIG / 'infer-diann2.7.yaml'
MODES = ('auto', 'fasta', 'library', 'report')
LIST_PATHS = ('mzml', 'library', 'report')
PATHS = ('output_dir', 'fasta', 'data_root', 'checkpoint', 'diann20', 'diann27', 'diann232', 'parent_library')
COUNTS = ('threads', 'workers', 'batch_size', 'rounds')
THRESHOLDS = ('fdr', 'library_q', 'mbr_candidate_q')
SWITCHES = ('use_cuda', 'mbr')
SECTIONS = {
    'General': {'dry_run', 'output_dir', 'threads', 'use_cuda', 'gpu'},
    'Loader': {'workers', 'batch_size'},
    'Input': {'mode', 'mzml', 'fasta', 'library', 'report', 'data_root'},
    'Search': {'candidate_source', 'diann_path', 'second_round', 'library_q'},
    'Infer': {'checkpoint', 'fdr'},
    'MBR': {'enabled'},
}
BINS = {'2.0': 'diann20', '2.3.2': 'diann232', '2.7': 'diann27'}
LEGACY = {*LIST_PATHS, *PATHS, *COUNTS, *THRESHOLDS, *SWITCHES, 'mode', 'gpu', 'report_version'}


class ProjectLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError('Duplicate YAML keys are not allowed')
        return values


def normalize_mbr(data, groups):
    """Accept the short profiles and older detailed profiles at the YAML boundary."""
    data = data.copy()
    mbr = data.get('MBR', {})
    if not isinstance(mbr, dict):
        raise ValueError('MBR must be a mapping')
    mbr = mbr.copy()
    for name, keys in groups.items():
        if name == 'Rescue':
            old = {key: mbr.pop(key) for key in keys if key in mbr}
        else:
            old = data.pop(name, {})
        nested = mbr.get(name, {})
        if not isinstance(nested, dict) or not isinstance(old, dict):
            raise ValueError(f'MBR.{name} must be a mapping')
        duplicate = old.keys() & nested.keys()
        if duplicate:
            raise ValueError(f'MBR.{name}: duplicate settings in old and new locations {duplicate}')
        extra = (old.keys() | nested.keys()) - keys.keys()
        if extra:
            raise ValueError(f'MBR.{name}: unknown settings {extra}')
        if old:
            mbr[name] = old | nested
    if mbr:
        data['MBR'] = mbr
    return data


def project_settings(data):
    if set(data) <= LEGACY:
        return data
    advanced = defaults()
    values = {'details': {}}
    for section, items in normalize_mbr(data, advanced['MBR']).items():
        if (section not in SECTIONS and section not in advanced) or not isinstance(items, dict):
            raise ValueError(f'Unknown or invalid configuration section {section}')
        if section == 'Protein' and 'joint_filter' in items:
            # Older templates used this to request a separate joint table.
            items = items.copy()
            if type(items.pop('joint_filter')) is not bool:
                raise ValueError('Protein.joint_filter must be true or false')
        simple = SECTIONS.get(section, set())
        extra = set(items) - simple - set(advanced.get(section, {}))
        if extra:
            raise ValueError(f'{section}: unknown settings {extra}')
        values.update({k: v for k, v in items.items() if k in simple})
        if set(items) - simple:
            values['details'][section] = {k: v for k, v in items.items() if k not in simple}
    if 'enabled' in values:
        values['mbr'] = values.pop('enabled')
    toggle = values.pop('second_round', True)
    if type(toggle) is not bool:
        raise ValueError('Search.second_round must be true or false')
    values['rounds'] = 2 if toggle else 1
    version = str(values.get('candidate_source', '2.7'))
    if version not in POLICIES:
        raise ValueError('Search.candidate_source must be "2.0", "2.3.2" or "2.7"')
    values['candidate_source'] = version
    if 'diann_path' in values:
        paths = values.pop('diann_path')
        if version == '2.7':
            if not isinstance(paths, list) or len(paths) != 2 or not all(isinstance(p, str) for p in paths):
                raise ValueError('Search.diann_path must be [2.3.2 path, 2.7 path] in mixed mode')
            values['diann232'], values['diann27'] = paths
        else:
            if not isinstance(paths, str):
                raise ValueError(f'Search.diann_path must be a single path for {version}')
            values[BINS[version]] = paths
    pairs = values.pop('report', [])
    if pairs is None:
        pairs = []
    if not isinstance(pairs, list) or any(not isinstance(x, list) or len(x) != 2 for x in pairs):
        raise ValueError('Input.report must be a list of [report.parquet, all_lib.parquet] pairs')
    if pairs:
        if values.get('library') or values.get('fasta'):
            raise ValueError('Input.report already includes the output library. Leave Input.library and fasta empty')
        values['report_pairs'] = pairs
    return values


def read_settings(path):
    def local(value, key):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{key}: expected a nonempty path')
        return (path.parent / Path(value).expanduser()).resolve()

    data = yaml.load(path.read_text(encoding='utf-8-sig'), Loader=ProjectLoader)
    if not isinstance(data, dict):
        raise ValueError(f'{path}: expected a YAML mapping')
    data = project_settings(data)
    if 'report_pairs' in data:
        data['report_pairs'] = [(local(report, 'Input.report'), local(lib, 'Input.report'))
                                for report, lib in data['report_pairs']]
    for key in LIST_PATHS:
        items = data.get(key)
        if items is None:
            items = []
        if not isinstance(items, (str, list)):
            raise ValueError(f'{key}: expected a path or list')
        data[key] = [local(x, key) for x in (items if isinstance(items, list) else [items])]
    for key in PATHS:
        if data.get(key) is not None:
            data[key] = local(data[key], key)
    return data


def binary_path(version, value):
    if value is None:
        return ROOT / 'tools' / f'diann-{version}' / 'diann-linux'
    value = value.expanduser().resolve()
    return value / 'diann-linux' if value.is_dir() else value


def arguments(argv=None):
    p = argparse.ArgumentParser(description='piDIA-CLIP inference from a project YAML',
                                allow_abbrev=False, argument_default=argparse.SUPPRESS)
    p.add_argument('--config', type=Path, help=f'Project YAML (default: config/{DEFAULT.name})')
    p.add_argument('--dry-run', action=argparse.BooleanOptionalAction, help='check inputs without executing')
    p.add_argument('--mode', choices=MODES)
    p.add_argument('--candidate-source', choices=tuple(POLICIES))
    p.add_argument('--second-round', action=argparse.BooleanOptionalAction)
    p.add_argument('--report-version', choices=tuple(POLICIES), help=argparse.SUPPRESS)
    for name in LIST_PATHS:
        p.add_argument('--' + name, type=Path, action='extend', nargs='+')
    for name in PATHS:
        flag = '--out' if name == 'output_dir' else '--' + name.replace('_', '-')
        p.add_argument(flag, dest=name, type=Path,
                       help=argparse.SUPPRESS if name == 'parent_library' else None)
    for name in (*COUNTS, 'gpu'):
        p.add_argument('--' + name.replace('_', '-'), type=int)
    for name in THRESHOLDS:
        p.add_argument('--' + name.replace('_', '-'), type=float)
    for name in SWITCHES:
        p.add_argument('--' + name.replace('_', '-'), action=argparse.BooleanOptionalAction)
    cli = vars(p.parse_args(argv))
    explicit = cli.pop('config', None)
    # Preserve self-contained legacy commands even if the user's main YAML has different inputs.
    standalone = explicit is None and 'output_dir' in cli and ('mzml' in cli or 'report' in cli)
    path = None if standalone else (explicit or DEFAULT).expanduser().resolve()
    values = dict(details={}, dry_run=False, candidate_source='2.7', mode='auto', mzml=[], library=[], report=[], report_version=None, gpu=None,
                  use_cuda=True, mbr=False, threads=16, batch_size=256, workers=4, rounds=2,
                  fdr=0.01, library_q=0.05, **dict.fromkeys(PATHS))
    if path:
        try:
            values.update(read_settings(path))
        except (ValueError, OSError, yaml.YAMLError) as e:
            p.error(str(e))
    if 'second_round' in cli:
        if 'rounds' in cli:
            p.error('Use either --second-round or --rounds')
        cli['rounds'] = 2 if cli.pop('second_round') else 1
    if 'report_pairs' in values and ('report' in cli or 'library' in cli):
        if 'report' not in cli or 'library' not in cli:
            p.error('Override paired inputs with both --report and --library')
        values.pop('report_pairs')
    values.update(cli)
    a = argparse.Namespace(**values)
    if not a.output_dir:
        p.error('Set output_dir in the YAML or pass --out')
    a.out = a.output_dir.expanduser().resolve()
    if a.mode not in MODES:
        p.error(f'mode must be one of {MODES}')
    if any(type(getattr(a, key)) is not bool for key in SWITCHES):
        p.error('use_cuda and mbr must be true or false')
    if a.gpu is not None and (type(a.gpu) is not int or a.gpu < 0):
        p.error('gpu must be a non-negative integer or null')
    if any(type(getattr(a, k)) is not int for k in COUNTS) or min(a.threads, a.batch_size) < 1 or a.workers < 0:
        p.error('Expected integer threads and batch_size >= 1, workers >= 0')
    if a.rounds not in (1, 2):
        p.error('rounds must be 1 or 2')
    if not a.mbr:
        a.rounds = 1
    for key in ('fdr', 'library_q'):
        q = getattr(a, key)
        if type(q) not in (int, float) or not 0 < q <= 1:
            p.error(f'{key} must be in (0, 1]')
    if type(a.dry_run) is not bool:
        p.error('General.dry_run must be true or false')
    try:
        a.details = resolve_details(a, path)
    except ValueError as exc:
        p.error(str(exc))
    a.mbr_candidate_q = a.details['MBR']['Rescue']['candidate_q']
    if a.report_version is not None:
        a.report_version = str(a.report_version)
        if a.report_version not in POLICIES:
            p.error('Unknown DIA-NN version')
    if a.report and len(a.library) != len(a.report):
        p.error('Supply one output library per report in matching order')
    if a.report:
        a.report_pairs = list(zip(a.report, a.library))
    elif not hasattr(a, 'report_pairs'):
        a.report_pairs = []
    inferred = 'report' if a.report_pairs else 'fasta' if a.fasta else 'library'
    if a.mode not in ('auto', inferred):
        p.error(f'mode={a.mode} conflicts with inputs for {inferred}')
    a.mode = inferred
    if a.fasta and (a.report_pairs or a.library):
        p.error('fasta conflicts with report/library')
    if not a.report_pairs and (a.parent_library or a.report_version):
        p.error('parent_library and report_version require report')
    if not a.report_pairs and (not a.mzml or (not a.fasta and len(a.library) != 1)):
        p.error('Set Input.mzml with fasta or library, or supply Input.report pairs')
    a.data_root = (a.data_root or ROOT / 'data').expanduser().resolve()
    a.policy = POLICIES[a.candidate_source]
    a.bins = {v: binary_path(v, getattr(a, BINS[v])) for v in a.policy.versions}
    if len(set(a.bins.values())) != len(a.bins):
        p.error('Mixed search requires distinct DIA-NN 2.3.2 and 2.7 paths')
    if not a.checkpoint:
        default = Path(yaml.safe_load(MODEL_CONFIG.read_text())['Infer']['checkpoint_path'])
        a.checkpoint = (MODEL_CONFIG.parent / default.expanduser()).resolve()
    return a
