from math import ceil
from typing import List
import pickle
from dataclasses import dataclass
from contextlib import contextmanager
import os
from tqdm import tqdm
import pandas as pd
import multiprocessing
from multiprocessing import shared_memory
import numpy as np
from numba import njit
from .MSUtils import SpectraObject, MSReader

# 配置日志
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# to accelerate the parallel processing, we use a global variable to store the peaks
shared_peaks_buf_name = None
shared_peaks_offsets = None

_NUMPY2 = int(np.__version__.split('.')[0]) >= 2


@njit(cache=True, fastmath=False, error_model='numpy')
def _query_peak32(peaks, mz, tolerance):
    """Original lookup with NumPy 2 scalar float32 rounding at each step."""
    target = np.float32(mz)
    left, right, start = 0, len(peaks) - 1, 0
    while left <= right:
        mid = (left + right) // 2
        if peaks[mid, 0] <= target:
            start = mid
            left = mid + 1
        else:
            right = mid - 1
    minimum, chosen = np.inf, start
    for i in range(start, len(peaks)):
        delta = np.float32(peaks[i, 0] - target)
        ppm = np.float32(np.float32(abs(delta) / target) * np.float32(1e6))
        if ppm < minimum:
            minimum, chosen = ppm, i
        signed = np.float32(np.float32(delta / target) * np.float32(1e6))
        if signed > np.float32(tolerance):
            break
    if minimum < np.float32(tolerance):
        signed_ppm = -minimum if peaks[chosen, 0] < target else minimum
        return float(peaks[chosen, 1]), signed_ppm, float(peaks[chosen, 0]), True
    return 0.0, 0.0, np.nan, False


@njit(cache=True, fastmath=False, error_model='numpy')
def _query_peak64(peaks, mz, tolerance):
    """Original lookup with NumPy 1 scalar promotion to float64."""
    left, right, start = 0, len(peaks) - 1, 0
    while left <= right:
        mid = (left + right) // 2
        if np.float64(peaks[mid, 0]) <= mz:
            start = mid
            left = mid + 1
        else:
            right = mid - 1
    minimum, chosen = np.inf, start
    for i in range(start, len(peaks)):
        delta = np.float64(peaks[i, 0]) - mz
        ppm = abs(delta) / mz * 1e6
        if ppm < minimum:
            minimum, chosen = ppm, i
        if delta / mz * 1e6 > tolerance:
            break
    if minimum < tolerance:
        signed_ppm = -minimum if np.float64(peaks[chosen, 0]) < mz else minimum
        return float(peaks[chosen, 1]), signed_ppm, float(peaks[chosen, 0]), True
    return 0.0, 0.0, np.nan, False


@njit(cache=True, fastmath=False, error_model='numpy')
def _batch_query(peaks, offsets, scans, targets, tolerance, numpy2):
    """Query selected shared-memory scans without Python per-peak loops."""
    intensity = np.zeros((len(targets), len(scans)), np.float64)
    ppm = np.zeros((len(targets), len(scans)), np.float64)
    observed = np.full((len(targets), len(scans)), np.nan, np.float64)
    matched = np.zeros((len(targets), len(scans)), np.bool_)
    for j in range(len(scans)):
        a, b = offsets[scans[j]]
        if a == b:
            continue
        spectrum = peaks[a:b]
        for i in range(len(targets)):
            if numpy2:
                intensity[i, j], ppm[i, j], observed[i, j], matched[i, j] = _query_peak32(spectrum, targets[i], tolerance)
            else:
                intensity[i, j], ppm[i, j], observed[i, j], matched[i, j] = _query_peak64(spectrum, targets[i], tolerance)
    return intensity, ppm, observed, matched


def _warmup_xic_kernel():
    # Compile/load once in the parent before forking extraction workers.
    _batch_query(
        np.zeros((1, 2), np.float32), np.array([[0, 1]], np.int64),
        np.array([0], np.int64), np.array([500.0], np.float64), 25.0, _NUMPY2)

def preprocess_fn(preprocessor):
    return preprocessor.preprocess()


def _set_shared_peaks(name, offsets):
    global shared_peaks_buf_name, shared_peaks_offsets
    shared_peaks_buf_name = name
    shared_peaks_offsets = offsets

@dataclass
class XICResult:
    """XIC 结果类"""
    rt_array: list[float]  # 保留时间数组
    intensity_array: list[float]  # 强度数组
    mz: float  # 目标质荷比
    ppm_array: list[float]  # PPM 误差
    scan_ids: list[int] | None = None
    scan_indices: list[int] | None = None
    observed_mz_array: list[float | None] | None = None
    match_valid_array: list[bool] | None = None
    isolation_lower_mz: list[float] | None = None
    isolation_upper_mz: list[float] | None = None


@dataclass
class LoadedMzML:
    """Own one read-only peak store until all configs using it have finished."""
    mzml_file: str
    rt_bin_size: float
    ms_clusters_infos: dict
    peaks_name: str
    peaks_offsets: list
    closed: bool = False

    def close(self):
        if self.closed:
            return
        try:
            try:
                shm = shared_memory.SharedMemory(name=self.peaks_name)
            except FileNotFoundError:
                pass
            else:
                try:
                    shm.unlink()
                finally:
                    shm.close()
        finally:
            self.closed = True
            if shared_peaks_buf_name == self.peaks_name:
                _set_shared_peaks(None, None)
            self.ms_clusters_infos.clear()
            self.peaks_offsets = []


class XICExtractor:
    """XIC 提取器类"""
    def __init__(self,
        ppm_tolerance: float = 25.0,
        rt_bin_size: float = 1.0,
        num_threads: int = 1,
        include_previous_ms1: bool = False
    ):
        """
        初始化 XIC 提取器

        参数:
            mzml_file: mzML 文件路径
            ppm_tolerance: 质量容差 (ppm)
            rt_bin_size: 保留时间分箱大小
            num_threads: 并行处理的线程数s
        """
        self.ppm_tolerance = ppm_tolerance
        self.rt_bin_size = rt_bin_size
        self.num_threads = num_threads
        self.include_previous_ms1 = include_previous_ms1

    def load_mzml(self, mzml_file: str):
        """加载 mzML 文件并转换为 MSObject 列表"""

        def format_ms_clusters(spectra_objects: list[SpectraObject], rt_bin_size: float):
            """
            将 MSObject 列表转换为簇格式, 并记录每个cluster的rt

            参数:
                ms_objects: MSObject 列表, 按rt排序
            """

            # 按rt排序
            spectra_objects.sort(key=lambda x: x.retention_time)

            # create shared memory for peaks
            total_peaks_num = sum(len(spectra_obj.peaks) for spectra_obj in spectra_objects)
            peaks_array = np.empty(shape=(total_peaks_num, 2), dtype=np.float32)
            current_offset = 0
            offsets = []
            for spectra_obj in spectra_objects:
                n = len(spectra_obj.peaks)
                if n == 0:
                    offsets.append((current_offset * 8, current_offset * 8))
                    continue
                peaks_array[current_offset:current_offset + n, :] = spectra_obj.peaks
                start_byte = current_offset * 8
                end_byte = (current_offset + n) * 8
                offsets.append((start_byte, end_byte))
                current_offset += n

            rt_indices = [(-1, -1)] * (int(spectra_objects[-1].retention_time / rt_bin_size) + 1)
            ms_clusters = []

            current_cluster = None
            for index, spectra_obj in enumerate(spectra_objects):
                if spectra_obj.level == 1:
                    if not current_cluster:
                        current_cluster = {'rt': spectra_obj.retention_time, 'ms1': index, 'ms1_scan_id': spectra_obj.scan_number, 'ms1_range': spectra_obj.scan['scan_window'], 'ms2': []}
                    else:
                        ms_clusters.append(current_cluster)
                        rt_index = int(current_cluster['rt'] / rt_bin_size)
                        if rt_indices[rt_index][0] == -1 or rt_indices[rt_index][1] == -1:
                            rt_indices[rt_index] = (len(ms_clusters) - 1, len(ms_clusters) - 1)
                        rt_indices[rt_index] = (rt_indices[rt_index][0], len(ms_clusters) - 1)
                        current_cluster = {'rt': spectra_obj.retention_time, 'ms1': index, 'ms1_scan_id': spectra_obj.scan_number, 'ms1_range': spectra_obj.scan['scan_window'], 'ms2': []}
                elif spectra_obj.level == 2:
                    if current_cluster is None:
                        current_cluster = {'rt': spectra_obj.retention_time, 'ms1': None, 'ms1_scan_id': None, 'ms2': []}
                    current_cluster['ms2'].append({'mz_min': spectra_obj.precursor_window[0], 'mz_max': spectra_obj.precursor_window[1], 'index': index, 'scan_id': spectra_obj.scan_number, 'rt':spectra_obj.retention_time})

            if current_cluster:
                ms_clusters.append(current_cluster)
                rt_index = int(current_cluster['rt'] / rt_bin_size)
                if rt_indices[rt_index][0] == -1 or rt_indices[rt_index][1] == -1:
                    rt_indices[rt_index] = (len(ms_clusters) - 1, len(ms_clusters) - 1)
                rt_indices[rt_index] = (rt_indices[rt_index][0], len(ms_clusters) - 1)

            # Allocate after scan indexing has succeeded, so invalid scan
            # sequences cannot leave an ownerless shared-memory allocation.
            shared_peaks_buf = shared_memory.SharedMemory(create=True, size=peaks_array.nbytes)
            try:
                assert peaks_array.nbytes == current_offset * 8
                shared_peaks_buf.buf[:peaks_array.nbytes] = peaks_array.tobytes()
            except BaseException:
                shared_peaks_buf.unlink()
                raise
            finally:
                shared_peaks_buf.close()
            return {
                'ms_clusters': ms_clusters,
                'rt_indices': rt_indices,
                'peaks_name': shared_peaks_buf.name,
                'peaks_offsets': offsets,
            }

        reader = MSReader(thread_num=self.num_threads)
        spectra_objects = reader.read_to_spectra_objects(mzml_file)

        if not spectra_objects:
            raise ValueError("未能从 mzML 文件中读取到谱图数据")

        ms_clusters_infos = format_ms_clusters(spectra_objects, self.rt_bin_size)
        return ms_clusters_infos

    @contextmanager
    def open_mzml(self, mzml_file: str):
        """Parse once; release the shared store on success or failure."""
        logging.info(f"load mzml file {mzml_file} with {self.num_threads} threads...")
        ms_clusters_infos = self.load_mzml(mzml_file)
        loaded = LoadedMzML(
            os.path.realpath(mzml_file), self.rt_bin_size, ms_clusters_infos,
            ms_clusters_infos['peaks_name'], ms_clusters_infos['peaks_offsets'])
        try:
            yield loaded
        finally:
            loaded.close()

    def extract_xics(self, mzml_file: str, df: pd.DataFrame) -> List[tuple[List[XICResult], List[XICResult]]]:
        """Compatible single-config API, owning its own load/release cycle."""
        with self.open_mzml(mzml_file) as loaded:
            return self.extract_from_loaded(loaded, df)

    def extract_from_loaded(self, loaded: LoadedMzML, df: pd.DataFrame):
        """Extract one config without loading or unlinking its shared spectra."""
        if loaded.closed:
            raise ValueError('Loaded mzML is already closed')
        if loaded.rt_bin_size != self.rt_bin_size:
            raise ValueError('Loaded mzML has a different RT bin size')
        _set_shared_peaks(loaded.peaks_name, loaded.peaks_offsets)
        ms_clusters_infos = loaded.ms_clusters_infos
        rt_indices = ms_clusters_infos['rt_indices']
        ms_clusters = ms_clusters_infos['ms_clusters']

        # 预处理XIC条目
        logging.info(f"preprocess xic entries with {self.num_threads} threads...")
        xic_entries = []
        if self.num_threads > 1:
            chunk_size = max(1, ceil(len(df) / self.num_threads))
            chunks = [df.iloc[i:i + chunk_size] for i in range(0, len(df), chunk_size)]

            # 创建预处理器
            preprocessors = []
            for i, chunk in enumerate(chunks):
                preprocessor = RangePreprocessor(
                    df=chunk,
                    rt_indices=rt_indices,
                    ms_clusters=ms_clusters,
                    rt_bin_size=self.rt_bin_size,
                    include_previous_ms1=self.include_previous_ms1,
                )
                preprocessors.append(preprocessor)

            with multiprocessing.Pool(processes=self.num_threads) as pool:
                results = list(tqdm(
                    pool.imap(preprocess_fn, preprocessors),
                    total=len(preprocessors),
                    desc=f"预处理XIC条目"
                ))
                # 收集处理结果
                for result in results:
                    if result:
                        xic_entries.extend(result)
        else:
            preprocessor = RangePreprocessor(
                df=df,
                rt_indices=rt_indices,
                ms_clusters=ms_clusters,
                rt_bin_size=self.rt_bin_size,
                include_previous_ms1=self.include_previous_ms1,
            )
            xic_entries = preprocessor.preprocess()

        # 提取XIC
        logging.info(f"extract xics with {self.num_threads} threads...")
        _warmup_xic_kernel()
        xics = []
        if self.num_threads > 1:
            # 将数据划分为多个块
            chunk_size = max(1, ceil(len(xic_entries) / self.num_threads))
            chunks = [xic_entries[i:i + chunk_size] for i in range(0, len(xic_entries), chunk_size)]

            preprocessors = []
            for i, chunk in enumerate(chunks):
                preprocessor = ExtractPreprocessor(
                    xic_entries=chunk,
                    ppm_tolerance=self.ppm_tolerance
                )
                preprocessors.append(preprocessor)

            # 创建进程池并并行处理
            with multiprocessing.Pool(
                    processes=self.num_threads, initializer=_set_shared_peaks,
                    initargs=(loaded.peaks_name, loaded.peaks_offsets)) as pool:
                results = list(tqdm(
                    pool.imap(preprocess_fn, preprocessors),
                    total=len(chunks),
                    desc=f"提取XIC (使用{self.num_threads}个进程)"
                ))

                # 合并结果
                for result in results:
                    xics.extend(result)
        else:
            # 单线程处理
            preprocessor = ExtractPreprocessor(
                xic_entries=xic_entries,
                ppm_tolerance=self.ppm_tolerance,
            )
            xics = preprocessor.preprocess()

        return xics

class RangePreprocessor:
    def __init__(
            self,
            df: pd.DataFrame,
            rt_indices: list[tuple[int, int]],
            ms_clusters: list[dict],
            rt_bin_size: float,
            include_previous_ms1: bool = False,
        ):
        self.df = df
        self.rt_indices = rt_indices
        self.ms_clusters = ms_clusters
        self.include_previous_ms1 = include_previous_ms1
        self.rt_bin_size = rt_bin_size

    def preprocess(self):
        def calculate_isotope_mzs(mz: float, charge: int, num_isotopes: int = 4) -> List[float]:
            """计算同位素峰的质荷比"""
            isotope_mzs = [mz]
            for i in range(1, num_isotopes):
                # 碳同位素间隔约为 1.0033 Da
                isotope_mz = mz + (i * 1.00335483507) / charge
                isotope_mzs.append(isotope_mz)
            return isotope_mzs

        xic_entries = []
        for index, row in self.df.iterrows():
            precursor_mzs = calculate_isotope_mzs(float(row["precursor_mz"]), int(row["charge"]))
            fragment_mzs = [float(mz) for mz in row["fragment_mz"].split(",")]

            assert 'rt_start' in row and 'rt_stop' in row, "rt_range mode requires rt_start and rt_stop columns"
            rt_start = float(row["rt_start"]) * 60
            rt_stop = float(row["rt_stop"]) * 60
            ms_cluster = self._get_ms_scan_by_rt_range((rt_start, rt_stop), precursor_mzs[0])

            xic_entries.append(
                {
                    "precursor_mzs": precursor_mzs,
                    "fragment_mzs": fragment_mzs,
                    "ms_cluster": ms_cluster
                }
            )
        return xic_entries

    def _get_ms_scan_by_rt_range(self, rt_range: tuple[float, float], precursor_mz: float) -> list[dict]:
        """
        获取指定保留时间范围内的峰

        参数:
            rt_range: (rt_min, rt_max) 元组

        返回:
            峰列表，每个元素为 (mz, intensity) 元组
        """
        rt_low, rt_high = rt_range
        # Clamp lookup indices only; retain exact RT bounds for scan selection.
        bin_low = max(0, int(rt_low / self.rt_bin_size))
        bin_high = min(len(self.rt_indices) - 1, int(rt_high / self.rt_bin_size))
        low_index = -1
        high_index = -1
        for bin_index in range(bin_low, bin_high + 1):
            if self.rt_indices[bin_index][0] != -1 and self.rt_indices[bin_index][1] != -1:
                if low_index == -1:
                    low_index = self.rt_indices[bin_index][0]
                    break

        for bin_index in range(bin_high, bin_low - 1, -1):
            if self.rt_indices[bin_index][0] != -1 and self.rt_indices[bin_index][1] != -1:
                if high_index == -1:
                    high_index = self.rt_indices[bin_index][1]
                    break

        if low_index == -1 or high_index == -1:
            clusters = self.ms_clusters
        else:
            if low_index > 0:
                low_index -= 1 # 有可能 low_index-1 的 ms1 rt不在范围，但是 ms2 rt在范围
            clusters = self.ms_clusters[low_index:high_index + 1]

        # filter clusters by rt range
        # clusters = [cluster for cluster in clusters if cluster['rt'] >= rt_low and cluster['rt'] <= rt_high]
        greedy_index = 0
        results = []
        for cluster in clusters:
            result = {'ms1': None, 'ms2': None}

            # select ms1
            selected_ms1 = None
            if cluster['ms1'] is not None and rt_low <= cluster['rt'] <= rt_high:
                selected_ms1 = {'index': cluster['ms1'], 'rt': cluster['rt'], 'scan_id': cluster.get('ms1_scan_id')}
            result['ms1'] = selected_ms1

            # select ms2
            selected_ms2 = None
            if (0 <= greedy_index < len(cluster['ms2'])
                and cluster['ms2'][greedy_index]['mz_min'] <= precursor_mz <= cluster['ms2'][greedy_index]['mz_max']
                and rt_low <= cluster['ms2'][greedy_index]['rt'] <= rt_high
            ):
                selected_ms2 = dict(cluster['ms2'][greedy_index])
            else:
                for index, ms2 in enumerate(cluster['ms2']):
                    if (ms2['mz_min'] <= precursor_mz <= ms2['mz_max']
                        and rt_low <= ms2['rt'] <= rt_high
                    ):
                        selected_ms2 = dict(ms2)
                        greedy_index = index
                        break
            if self.include_previous_ms1 and cluster['ms1'] is not None and selected_ms2 is not None:
                # Preserve the selected MS2's preceding MS1 even just outside the RT window.
                selected_ms1 = {'index': cluster['ms1'], 'rt': cluster['rt'], 'scan_id': cluster.get('ms1_scan_id')}
                result['ms1'] = selected_ms1
            # Preserve legacy peak extraction even outside the declared MS1 range.
            # Previous-MS1 pairing only selects already-extracted XIC points.
            result['ms2'] = selected_ms2
            if selected_ms1 is not None or selected_ms2 is not None:
                results.append(result)
            else:
                continue
        return results

class ExtractPreprocessor:
    def __init__(
            self,
            xic_entries: list[dict],
            ppm_tolerance: float,
        ):
        self.xic_entries = xic_entries
        self.ppm_tolerance = ppm_tolerance

    def preprocess(self) -> list[tuple[List[XICResult], List[XICResult]]]:
        """Extract the original XIC values using compiled batched lookups."""
        peaks_buf = shared_memory.SharedMemory(name=shared_peaks_buf_name)
        peaks = np.ndarray(
            (peaks_buf.size // 8, 2), dtype=np.float32, buffer=peaks_buf.buf)
        offsets = np.asarray(shared_peaks_offsets, dtype=np.int64) // 8
        xics = []
        try:
            for entry in self.xic_entries:
                parts = []
                for level, key in (('ms1', 'precursor_mzs'), ('ms2', 'fragment_mzs')):
                    selected = [c[level] for c in entry['ms_cluster']
                                if c[level] is not None]
                    rts = [scan['rt'] for scan in selected]
                    scans = np.array([scan['index'] for scan in selected], dtype=np.int64)
                    targets = np.array(entry[key], dtype=np.float64)
                    intensity, ppm, observed, matched = _batch_query(
                        peaks, offsets, scans, targets, float(self.ppm_tolerance), _NUMPY2)
                    parts.append([
                        XICResult(rts, intensity[i].tolist(), mz, ppm[i].tolist(),
                                  [scan.get("scan_id") for scan in selected], scans.tolist(),
                                  observed_mz_array=[float(value) if ok else None
                                                     for value, ok in zip(observed[i], matched[i])],
                                  match_valid_array=matched[i].tolist(),
                                  isolation_lower_mz=[scan['mz_min'] for scan in selected] if level == 'ms2' else None,
                                  isolation_upper_mz=[scan['mz_max'] for scan in selected] if level == 'ms2' else None)
                        for i, mz in enumerate(entry[key])])
                xics.append(tuple(parts))
            return xics
        finally:
            del peaks
            peaks_buf.close()
