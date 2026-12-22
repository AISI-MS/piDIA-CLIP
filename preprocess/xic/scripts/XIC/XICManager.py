"""Plan extraction tasks and own the lifetime of one raw group at a time."""
import logging
import os
import time
from dataclasses import dataclass
from typing import Sequence

from .Config import XICConfig
from .SourceIdentity import source_identity
from .LibraryMetadata import FRAGMENT_FIELDS, SOURCE_FIELDS
from .ParquetWriter import write_parquet
from .SpectraUtils import XICExtractor, TimsXICExtractor
from .DIANNInfoReader import DIANNInfoReader
from .DIANNOutReader import DIANNOutReader
from .DIANNParquetReader import DIANNParquetReader
from .LogParser import LogParser
from .RTWindow import prepare_rt_windows
from .MS1Pairing import pair_previous_ms1

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


@dataclass(frozen=True)
class XICTask:
    config: XICConfig
    raw_path: str
    metadata_paths: tuple[str, ...]
    output_path: str

    @property
    def source_key(self):
        # Never replace this with realpath: aliases have distinct legacy RNG keys.
        return os.path.abspath(self.raw_path)


@dataclass(frozen=True)
class RawGroup:
    raw_path: str
    backend: str
    rt_bin_size: float
    tasks: tuple[XICTask, ...]


@dataclass(frozen=True)
class RunPlan:
    raw_groups: tuple[RawGroup, ...]


@dataclass(frozen=True)
class TaskResult:
    config_path: str
    raw_path: str
    output_path: str
    rows: int


@dataclass(frozen=True)
class RunSummary:
    results: tuple[TaskResult, ...]
    total_seconds: float

    @property
    def total_rows(self):
        return sum(result.rows for result in self.results)


def parse_modified_sequence(modified_sequence: str) -> tuple[str, dict[int, str]]:
    """
    解析带修饰标记的序列，支持多种修饰格式：
    - PEP(Phospho)TIDE
    - PEP(Phospho (P))TIDE
    - PEP[Phospho (P)]TIDE(Phospho)
    - PEP[Phospho [P]]TIDE[Phospho (P)]

    参数:
        modified_sequence: 带修饰标记的序列

    返回:
        原始序列和修饰信息
    """
    clean_sequence = ""
    modifications = {}
    i = 0
    pos = 0

    while i < len(modified_sequence):
        if i < len(modified_sequence) - 1 and modified_sequence[i+1] in ['(', '[']:
            # 找到一个氨基酸后面跟着修饰
            aa = modified_sequence[i]
            clean_sequence += aa
            pos = len(clean_sequence) - 1

            # 确定修饰的开始和结束符号
            start_symbol = modified_sequence[i+1]
            end_symbol = ')' if start_symbol == '(' else ']'

            # 找到完整的修饰（处理嵌套括号）
            start = i + 2  # 跳过开始符号
            paren_count = 1
            j = start

            while j < len(modified_sequence) and paren_count > 0:
                if modified_sequence[j] in ['(', '[']:
                    paren_count += 1
                elif modified_sequence[j] in [')', ']']:
                    paren_count -= 1
                j += 1

            if paren_count == 0:
                mod = modified_sequence[start:j-1]  # 去除最外层括号
                modifications[pos] = mod
                i = j  # 更新索引到修饰后的位置
                continue

        # 普通字符
        clean_sequence += modified_sequence[i]
        i += 1

    return clean_sequence, modifications

class XICManager:
    def __init__(self, configs: Sequence[XICConfig], *, output_dir=None):
        self.output_dir = os.path.abspath(output_dir) if output_dir is not None else None
        self.configs = tuple(configs)
        if not self.configs or any(not isinstance(c, XICConfig) for c in self.configs):
            raise TypeError('XICManager requires a nonempty sequence of XICConfig objects')

    def run(self) -> RunSummary:
        start = time.perf_counter()
        plan = self.build_plan()
        for group in plan.raw_groups:
            for task in group.tasks:
                os.makedirs(os.path.dirname(task.output_path), exist_ok=True)
        results = []
        for group in plan.raw_groups:
            results.extend(self._run_raw_group(group))
        return RunSummary(tuple(results), time.perf_counter() - start)

    def build_plan(self) -> RunPlan:
        groups = {}
        outputs = set()
        inputs = set()
        for config in self.configs:
            for directory in config.dirs:
                filename = self._find_ms_filename(directory)
                raw = os.path.join(directory, filename)
                backend = 'tims' if config.is_tims else 'mzml'
                if (backend == 'tims') != filename.endswith('.d'):
                    raise ValueError(f'is_tims={config.is_tims} does not match raw: {raw}')
                work = os.path.join(directory, config.work_dir)
                metadata = tuple(os.path.join(work, name) for name in config.metadata)
                for name in metadata:
                    if not os.path.isfile(name):
                        raise FileNotFoundError(f'Metadata file does not exist: {name}')
                basename = f'{filename}.{config.output_suffix}.parquet'
                output = os.path.join(self.output_dir or config.output_dir, basename)
                if os.path.lexists(output):
                    raise FileExistsError(f'XIC already exists: {output}')
                output_key = os.path.realpath(output)
                if output_key in outputs:
                    raise ValueError(f'Multiple configs write the same output: {output}')
                outputs.add(output_key)
                inputs.update(os.path.realpath(p) for p in (raw, *metadata))
                key = (os.path.realpath(raw), backend, config.rt_bin_size)
                groups.setdefault(key, []).append(XICTask(config, raw, metadata, output))
        if outputs & inputs:
            raise ValueError(f'Output overwrites an input file: {sorted(outputs & inputs)}')
        return RunPlan(tuple(RawGroup(*key, tuple(tasks)) for key, tasks in groups.items()))

    @staticmethod
    def _find_ms_filename(directory):
        candidates = sorted(entry.name for entry in os.scandir(directory)
                            if (entry.name.endswith('.mzML') and entry.is_file())
                            or (entry.name.endswith('.d') and entry.is_dir()))
        if not candidates:
            raise ValueError(f'No mzML file or tims file found in {directory}')
        if len(candidates) != 1:
            raise ValueError(f'Multiple raw files in {directory}: {candidates}')
        return candidates[0]

    def _run_raw_group(self, group):
        logging.info('Processing %s group: %s (%d configs)',
                     group.backend, group.raw_path, len(group.tasks))
        if group.backend == 'tims':
            return [self._run_task(task) for task in group.tasks]

        # Prepare the first report before paying the cost of loading the mzML.
        first, *rest = group.tasks
        prepared = self._prepare_task(first)
        loader = self._make_extractor(first)
        with loader.open_mzml(first.raw_path) as loaded:
            results = [self._run_task(first, loaded, prepared)]
            del prepared
            for task in rest:
                logging.info('reuse loaded mzML for config: %s', task.config.config_path)
                results.append(self._run_task(task, loaded))
        return results

    def _run_task(self, task, loaded=None, prepared=None):
        logging.info('Processing config: %s; raw: %s', task.config.config_path, task.raw_path)
        peptide_infos = self._prepare_task(task) if prepared is None else prepared
        xics = self._extract_task(task, peptide_infos, loaded)
        logging.info('MS1 pairing=%s max_gap_sec=%s (0 means unlimited)',
                     task.config.ms1_pairing, task.config.ms1_max_gap_sec)
        records = self._build_records(peptide_infos, xics, task.config.ms1_pairing, task.config.ms1_max_gap_sec,
                                      extraction_ppm_tolerance=task.config.ppm_tolerance,
                                      **source_identity(task.raw_path, task.config.project_id))
        return self._write_task(task, records)

    @staticmethod
    def _prepare_task(task):
        config = task.config
        reader_type = {
            'diann-1.7-info': DIANNInfoReader,
            'diann-1.7-out': DIANNOutReader,
            'parquet': DIANNParquetReader,
        }[config.meta_type]
        reader = reader_type()
        reader.read(*task.metadata_paths)
        logging.info('read %d results from %s', len(reader.df), task.metadata_paths)
        peptide_infos = reader.get_all_peptide_info()
        if config.filter == 'target':
            peptide_infos = peptide_infos[peptide_infos['label'] == 1]
        elif config.filter == 'decoy':
            peptide_infos = peptide_infos[peptide_infos['label'] == 0]
        logging.info('after filtering, %d peptides left', len(peptide_infos))
        if peptide_infos['rt_start'].isna().any() or peptide_infos['rt_stop'].isna().any():
            raise ValueError(f'rt_start or rt_stop is missing: {config.config_path}')
        result = prepare_rt_windows(
            peptide_infos, config.rt_jitter_enabled, config.rt_jitter_ratio,
            config.rt_jitter_seed, source_key=task.source_key)
        logging.info('RT jitter enabled=%s ratio=%s seed=%s (RT units: minutes)',
                     config.rt_jitter_enabled, config.rt_jitter_ratio, config.rt_jitter_seed)
        return result

    @staticmethod
    def _make_extractor(task):
        config = task.config
        if config.is_tims:
            logging.warning('TIMS legacy aggregation combines mobility peaks/frames: '
                            'observed_mz, match_valid and per-scan isolation fields are unavailable (null)')
            report = task.metadata_paths[-1]
            log_file = report.replace('.parquet', '.log.txt')
            # Older report formats also have an adjacent log, without replacing
            # the report itself when its extension is not .parquet.
            if log_file == report:
                log_file = os.path.splitext(report)[0] + '.log.txt'
            try:
                im_tolerance = LogParser(log_file).parse()['IM window']
            except FileNotFoundError:
                im_tolerance = None
            if im_tolerance is not None:
                return TimsXICExtractor(num_threads=config.threads,
                                        im_tolerance=im_tolerance,
                                        ppm_tolerance=config.ppm_tolerance)
            raise ValueError(f'TIMS extraction requires an IM window in {log_file}')
        return XICExtractor(num_threads=config.threads,
                            ppm_tolerance=config.ppm_tolerance,
                            rt_bin_size=config.rt_bin_size,
                            include_previous_ms1=config.ms1_pairing == "previous")

    def _extract_task(self, task, peptide_infos, loaded):
        extractor = self._make_extractor(task)
        if loaded is None:
            return extractor.extract_xics(task.raw_path, peptide_infos)
        return extractor.extract_from_loaded(loaded, peptide_infos)

    @staticmethod
    def _build_records(peptide_infos, xics, ms1_pairing="none", ms1_max_gap_sec=0.0, extraction_ppm_tolerance=None, project_id=None, file_id=None):
        logging.info(f"start to process modifications of {len(peptide_infos)} peptides")
        datas = []
        for id, (index, peptide_info) in enumerate(peptide_infos.iterrows()):
            precursor_xics, fragment_xics = xics[id]
            if precursor_xics is None or fragment_xics is None:
                continue
            pairing = {}
            if ms1_pairing == 'previous':
                precursor_xics, pairing = pair_previous_ms1(precursor_xics, fragment_xics, ms1_max_gap_sec)
            fragment_mzs = [xic.mz for xic in fragment_xics]
            lib_intensities = peptide_info.get('frag_lib_rel_intensity')
            if lib_intensities is not None:
                requested_mzs = [float(mz) for mz in peptide_info['fragment_mz'].split(',')]
                precursor = f"{peptide_info['peptide']}/{peptide_info['charge']} (label={peptide_info['label']})"
                if not len(requested_mzs) == len(fragment_mzs) == len(lib_intensities):
                    raise ValueError(f'{precursor}: fragment count mismatch: requested={len(requested_mzs)}, '
                                     f'traces={len(fragment_mzs)}, intensities={len(lib_intensities)}')
                for position, (requested, returned) in enumerate(zip(requested_mzs, fragment_mzs)):
                    if requested != returned:
                        raise ValueError(f'{precursor}: fragment {position} requested m/z {requested}, '
                                         f'extractor returned {returned}')
            requested_mzs = [float(mz) for mz in peptide_info['fragment_mz'].split(',')]
            if fragment_mzs != requested_mzs:
                raise ValueError('Fragment trace order differs from library transition order')
            for field in FRAGMENT_FIELDS:
                values = peptide_info.get(field)
                if values is not None and len(values) != len(fragment_mzs):
                    raise ValueError(f'{field} is not aligned to frag_mz')
            for traces in (precursor_xics, fragment_xics):
                for trace in traces:
                    for field in ('intensity_array', 'ppm_array', 'observed_mz_array',
                                  'match_valid_array', 'isolation_lower_mz', 'isolation_upper_mz'):
                        values = getattr(trace, field, None)
                        if values is not None and len(values) != len(trace.rt_array):
                            raise ValueError(f'{field} is not aligned to its scan axis')
            modified_peptide = peptide_info['peptide']
            sequence, modification = parse_modified_sequence(modified_peptide)

            if not modification == {}:
                for key, value in modification.items():
                    value = value.strip()
                    if value == 'UniMod:4':
                        modification[key] = 'Carbamidomethyl'
                    elif value == 'UniMod:35':
                        modification[key] = 'Oxidation'
                    elif value == 'UniMod:1':
                        modification[key] = 'Acetyl'
                    elif value == 'UniMod:21':
                        modification[key] = 'Phospho'
                    else:
                        raise ValueError(f"未知修饰: {value}")

            datas.append({
                'pre': {
                    'chrom': [xic.intensity_array for xic in precursor_xics],
                    'ppm': [xic.ppm_array for xic in precursor_xics],
                    'observed_mz': [getattr(xic, 'observed_mz_array', None) for xic in precursor_xics],
                    'match_valid': [getattr(xic, 'match_valid_array', None) for xic in precursor_xics],
                    'RT': precursor_xics[0].rt_array,
                    'mz': [precursor_xic.mz for precursor_xic in precursor_xics],
                    'peptide': sequence,
                    'charge': peptide_info['charge'],
                    'modification': modification,
                },
                'frag': {
                    'chrom': [xic.intensity_array for xic in fragment_xics],
                    'ppm': [xic.ppm_array for xic in fragment_xics],
                    'observed_mz': [getattr(xic, 'observed_mz_array', None) for xic in fragment_xics],
                    'match_valid': [getattr(xic, 'match_valid_array', None) for xic in fragment_xics],
                    'RT': fragment_xics[0].rt_array,
                    'mz': fragment_mzs,
                    'lib_rel_intensity': lib_intensities,
                },
                'extraction_ppm_tolerance': extraction_ppm_tolerance,
                'project_id': project_id,
                'file_id': file_id,
                'frag_isolation_lower_mz': getattr(fragment_xics[0], 'isolation_lower_mz', None),
                'frag_isolation_upper_mz': getattr(fragment_xics[0], 'isolation_upper_mz', None),
                **{name: peptide_info.get(name) for name in FRAGMENT_FIELDS + SOURCE_FIELDS},
                'ms1_pairing': ms1_pairing,
                'pre_scan_id': getattr(precursor_xics[0], 'scan_ids', None),
                'frag_scan_id': getattr(fragment_xics[0], 'scan_ids', None),
                **pairing,
                'label': int(peptide_info['label']),
                'diann_qvalue': peptide_info['diann_qvalue'],
                **{name: peptide_info.get(name) for name in (
                    'rt_observed_min', 'rt_predicted_min', 'rt_delta_min')},
                **{name: peptide_info[name] for name in (
                    'rt_start_original', 'rt_stop_original')},
            })

        logging.info(f"finish processing modifications of {len(peptide_infos)} peptides")

        return datas

    @staticmethod
    def _write_task(task, records):
        write_parquet(records, task.output_path)
        logging.info('XIC results saved to %s', task.output_path)
        return TaskResult(task.config.config_path, task.raw_path, task.output_path, len(records))
