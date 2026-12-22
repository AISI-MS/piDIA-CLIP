from alphatims.bruker import TimsTOF
import pandas as pd
from dataclasses import dataclass
import numpy as np
import multiprocessing
from tqdm import tqdm
from math import ceil

# 配置日志
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

@dataclass
class XICResult:
    """XIC 结果类"""
    rt_array: list[float]  # 保留时间数组
    intensity_array: list[float]  # 强度数组
    mz: float  # 目标质荷比
    ppm_array: list[float]  # PPM 误差

def process_fn(processor) -> list[tuple[list[XICResult], list[XICResult]]]:
    return processor.process()

class TimsXICExtractor:
    def __init__(self,
        ppm_tolerance: float = 25.0,
        im_tolerance: float = 0.05,
        num_threads: int = 1
    ):
        self.ppm_tolerance = ppm_tolerance
        self.im_tolerance = im_tolerance
        self.num_threads = num_threads

    def extract_xics(self, tims_path, peptide_infos) -> list[tuple[list[XICResult], list[XICResult]]]:
        tims_data = TimsTOF(tims_path)
        logging.info(f"Tims data loaded")
        xic_entries = self.form_xic_entries(tims_data, peptide_infos)
        logging.info(f"XIC entries formed")
        if self.num_threads == 1:
            processor = ExtractProcessor(xic_entries, self.ppm_tolerance)
            return processor.process()
        else:
            chunk_size = max(1, ceil(len(xic_entries) / self.num_threads))
            chunks = [xic_entries[i:i + chunk_size] for i in range(0, len(xic_entries), chunk_size)]

            # 创建预处理器
            processors = []
            for i, chunk in enumerate(chunks):
                processor = ExtractProcessor(chunk, self.ppm_tolerance)
                processors.append(processor)

            xics = []
            with multiprocessing.Pool(processes=self.num_threads) as pool:
                results = list(tqdm(
                    pool.imap(process_fn, processors),
                    total=len(processors),
                    desc=f"Extracting XICs"
                ))
                # 收集处理结果
                for result in results:
                    if result:
                        xics.extend(result)
            return xics


    def form_xic_entries(self, tims_data, peptide_infos) -> list[tuple[dict, dict]]:
        xic_entries = []
        meta_manager = TimsMetaManager(tims_data.frames, tims_data.fragment_frames, tims_data.mobility_values)
        for index, peptide_info in tqdm(peptide_infos.iterrows(), total=len(peptide_infos), desc="Forming XIC entries"):
            try:
                precursor_mzs = self._calculate_isotope_mzs(float(peptide_info['precursor_mz']), int(peptide_info['charge']))
                fragment_mzs = [float(mz) for mz in peptide_info['fragment_mz'].split(",")]
                rt_start = float(peptide_info['rt_start']) * 60
                rt_stop = float(peptide_info['rt_stop']) * 60
                im_min = float(peptide_info['IM']) - self.im_tolerance
                im_max = float(peptide_info['IM']) + self.im_tolerance
                precursor_frame_ids = meta_manager.get_frame_ids((rt_start, rt_stop), (im_min, im_max), -1)
                precursor_scan_index_min, precursor_scan_index_max = meta_manager.get_scan_range((im_min, im_max))
                precursor_rt_list = meta_manager.get_rt_list(precursor_frame_ids)
                precursor_raw_datas = []
                for mz in precursor_mzs:
                    mz_slice = slice(
                        mz * (1 - self.ppm_tolerance / 10**6),
                        mz * (1 + self.ppm_tolerance / 10**6)
                    )
                    precursor_indices = tims_data[
                        precursor_frame_ids,
                        precursor_scan_index_min:precursor_scan_index_max,
                        0, #index 0 means that the quadrupole is not used
                        mz_slice,
                        "raw"
                    ]
                    precursor_raw_datas.append(
                        tims_data.convert_from_indices(
                            precursor_indices,
                            return_frame_indices=True,
                            return_scan_indices=True,
                            return_mz_values=True,
                            return_intensity_values=True,
                        )
                    )
                fragment_frame_ids = meta_manager.get_frame_ids((rt_start, rt_stop), (im_min, im_max), precursor_mzs[0])
                fragment_scan_index_min, fragment_scan_index_max = meta_manager.get_scan_range((im_min, im_max))
                fragment_rt_list = meta_manager.get_rt_list(fragment_frame_ids)
                fragment_raw_datas = []
                for mz in fragment_mzs:
                    mz_slice = slice(
                        mz * (1 - self.ppm_tolerance / 10**6),
                        mz * (1 + self.ppm_tolerance / 10**6)
                    )
                    fragment_indices = tims_data[
                        fragment_frame_ids,
                        fragment_scan_index_min:fragment_scan_index_max,
                        precursor_mzs[0],
                        mz_slice,
                        "raw"
                    ]
                    fragment_raw_datas.append(
                        tims_data.convert_from_indices(
                            fragment_indices,
                            return_frame_indices=True,
                            return_scan_indices=True,
                            return_mz_values=True,
                            return_intensity_values=True,
                        )
                    )
                xic_entries.append(
                    (
                        {
                            'frame_ids': precursor_frame_ids,
                            'rt_list': precursor_rt_list,
                            'raw_datas': precursor_raw_datas,
                            'target_mzs': precursor_mzs,
                        },
                        {
                            'frame_ids': fragment_frame_ids,
                            'rt_list': fragment_rt_list,
                            'raw_datas': fragment_raw_datas,
                            'target_mzs': fragment_mzs,
                        },
                    )
                )
            except Exception as e:
                logging.error(f"Error forming XIC entries: {e}")
                xic_entries.append((None, None))
                continue
        return xic_entries

    def _calculate_isotope_mzs(self, mz: float, charge: int, num_isotopes: int = 4) -> list[float]:
        """计算同位素峰的质荷比"""
        isotope_mzs = [mz]
        for i in range(1, num_isotopes):
            # 碳同位素间隔约为 1.0033 Da
            isotope_mz = mz + (i * 1.00335483507) / charge
            isotope_mzs.append(isotope_mz)
        return isotope_mzs

class ExtractProcessor:
    def __init__(self, xic_entries: list[tuple[dict, dict]], ppm_tolerance: int = 25):
        self.xic_entries = xic_entries
        self.ppm_tolerance = ppm_tolerance

    def process(self) -> list[tuple[list[XICResult], list[XICResult]]]:
        result = []
        for precursor_entries, fragment_entries in self.xic_entries:
            if precursor_entries is None or fragment_entries is None:
                result.append((None, None))
                continue
            precursor_xics = []
            precursor_frame_ids = precursor_entries['frame_ids']
            precursor_rt_list = precursor_entries['rt_list']
            precursor_raw_datas = precursor_entries['raw_datas']
            precursor_target_mzs = precursor_entries['target_mzs']
            for precursor_raw_data, precursor_target_mz in zip(precursor_raw_datas, precursor_target_mzs):
                precursor_int_ppm_map = self._cal_int_ppm_list(precursor_raw_data, precursor_target_mz)
                precursor_xics.append(self._form_pre_xic((precursor_frame_ids, precursor_rt_list), precursor_int_ppm_map, precursor_target_mz))

            fragment_xics = []
            fragment_frame_ids = fragment_entries['frame_ids']
            fragment_rt_list = fragment_entries['rt_list']
            fragment_raw_datas = fragment_entries['raw_datas']
            fragment_target_mzs = fragment_entries['target_mzs']
            for fragment_raw_data, fragment_target_mz in zip(fragment_raw_datas, fragment_target_mzs):
                fragment_int_ppm_map = self._cal_int_ppm_list(fragment_raw_data, fragment_target_mz)
                fragment_xics.append(self._get_xic_frag((fragment_frame_ids, fragment_rt_list), precursor_frame_ids, fragment_int_ppm_map, fragment_target_mz))

            result.append((precursor_xics, fragment_xics))
        return result

    def _cal_int_ppm_list(self, input_data: dict, target_mz: float):
        """
        对于每个frame，intensity改成加和，ppm改为取平均
        """
        frame_list = input_data['frame_indices']
        scan_list = input_data['scan_indices']
        mz_list = input_data['mz_values']
        ppm_list = [(mz - target_mz) / target_mz * 1e6 for mz in mz_list]
        int_list = input_data['intensity_values']
        result_map = {}

        current = (-1, -1)
        int_ppm_item = None
        int_ppm_accumulated = [0, 0]
        tmp_length = 0
        for frame_index, scan_index, ppm, intensity in zip(frame_list, scan_list, ppm_list, int_list):
            if current[0] == -1:
                current = (frame_index, scan_index)
                int_ppm_item = [intensity, ppm]
                continue
            if not current == (frame_index, scan_index):
                if frame_index != current[0]:
                    int_ppm_accumulated = [int_ppm_accumulated[0] + int_ppm_item[0], int_ppm_accumulated[1] + int_ppm_item[1]]
                    tmp_length += 1
                    result_map[current[0]] = (int_ppm_accumulated[0], int_ppm_accumulated[1] / tmp_length)

                    int_ppm_accumulated = [0, 0]
                    tmp_length = 0
                    int_ppm_item = [intensity, ppm]
                    current = (frame_index, scan_index)

                else: # scan_index changed
                    current = (frame_index, scan_index)
                    int_ppm_accumulated = [int_ppm_accumulated[0] + int_ppm_item[0], int_ppm_accumulated[1] + int_ppm_item[1]]
                    tmp_length += 1
                    int_ppm_item = [intensity, ppm]
            else:
                if abs(ppm) < abs(int_ppm_item[1]):
                    int_ppm_item = [intensity, ppm]
        if int_ppm_item is not None:
            int_ppm_accumulated = [int_ppm_accumulated[0] + int_ppm_item[0], int_ppm_accumulated[1] + int_ppm_item[1]]
            tmp_length += 1
            result_map[current[0]] = (int_ppm_accumulated[0], int_ppm_accumulated[1] / tmp_length)

        return result_map

    def _form_pre_xic(self,
        frame_rt: tuple[list[int], list[float]],
        int_ppm_map: dict,
        target_mz: float
    ):
        frame_ids, rt_list = frame_rt
        result = {
            'rt':[],
            'intensity':[],
            'ppm':[],
        }
        for frame_index, rt in zip(frame_ids, rt_list):
            if frame_index not in int_ppm_map:
                intensity = 0.0
                ppm = 0.0
            else:
                intensity, ppm = int_ppm_map[frame_index]
            result['rt'].append(rt)
            result['intensity'].append(intensity)
            result['ppm'].append(ppm)

        return XICResult(
            rt_array=result['rt'],
            intensity_array=result['intensity'],
            mz=target_mz,
            ppm_array=result['ppm']
        )

    def _get_xic_frag(self,
        frame_rt: tuple[list[int], list[float]],
        pre_frame_ids: list[int],
        int_ppm_map: dict,
        target_mz: float
    ):
        frame_ids, rt_list = frame_rt

        next_pre_frame_id = 1
        result = {'rt':[], 'intensity':[], 'ppm':[]}
        accumulate_info = {'rt': 0.0, 'intensity': 0.0, 'ppm': 0.0, 'num': 0}
        for frame_index, rt in zip(frame_ids, rt_list):
            if next_pre_frame_id < len(pre_frame_ids) and frame_index > pre_frame_ids[next_pre_frame_id]:
                if accumulate_info['num'] > 0:
                    result['rt'].append(accumulate_info['rt'] / accumulate_info['num'])
                    result['intensity'].append(accumulate_info['intensity'] / accumulate_info['num'])
                    result['ppm'].append(accumulate_info['ppm'] / accumulate_info['num'])
                accumulate_info = {'rt': 0.0, 'intensity': 0.0, 'ppm': 0.0, 'num': 0}
                next_pre_frame_id += 1

            if frame_index not in int_ppm_map:
                accumulate_info['rt'] += rt
                accumulate_info['intensity'] += 0.0
                accumulate_info['ppm'] += 0.0
                accumulate_info['num'] += 1
            else:
                intensity, ppm = int_ppm_map[frame_index]
                accumulate_info['rt'] += rt
                accumulate_info['intensity'] += intensity
                accumulate_info['ppm'] += ppm
                accumulate_info['num'] += 1

        if accumulate_info['num'] > 0:
            result['rt'].append(accumulate_info['rt'] / accumulate_info['num'])
            result['intensity'].append(accumulate_info['intensity'] / accumulate_info['num'])
            result['ppm'].append(accumulate_info['ppm'] / accumulate_info['num'])

        return XICResult(
            rt_array=result['rt'],
            intensity_array=result['intensity'],
            mz=target_mz,
            ppm_array=result['ppm']
        )

class TimsMetaManager:
    def __init__(self, frame_df: pd.DataFrame, fragment_frame_df: pd.DataFrame, mobility_list: list[float]):
        self.frame_df = frame_df[['Id', 'Time', 'MsMsType']].copy()
        self.fragment_frame_df = fragment_frame_df.copy()
        if 'IsolationMz' in self.fragment_frame_df.columns and 'IsolationWidth' in self.fragment_frame_df.columns:
            self.fragment_frame_df['IsolationMzMin'] = self.fragment_frame_df['IsolationMz'] - self.fragment_frame_df['IsolationWidth'] / 2
            self.fragment_frame_df['IsolationMzMax'] = self.fragment_frame_df['IsolationMz'] + self.fragment_frame_df['IsolationWidth'] / 2

        if all(mobility_list[i+1] <= mobility_list[i] for i in range(len(mobility_list)-1)):
            self.im_increase = False
        elif all(mobility_list[i+1] >= mobility_list[i] for i in range(len(mobility_list)-1)):
            self.im_increase = True
        else:
            raise ValueError("mobility_list 不是递增或递减的")
        self.mobility_list = sorted(mobility_list)

        # generate bin of ion mobility
        self.im_bin_size = (self.mobility_list[-1] - self.mobility_list[0]) / (len(self.mobility_list) - 1)
        bin_length = int(self.mobility_list[-1] / self.im_bin_size) + 1
        self.im_bin_list = [(-1, -1)] * bin_length
        for index, im in enumerate(self.mobility_list):
            bin_index = int(im / self.im_bin_size)
            if self.im_bin_list[bin_index][0] == -1 or self.im_bin_list[bin_index][1] == -1:
                self.im_bin_list[bin_index] = (index, index)
            else:
                self.im_bin_list[bin_index] = (self.im_bin_list[bin_index][0], index)

    def get_interval(self):
        msms0_ids = self.frame_df[self.frame_df['MsMsType'] == 0]['Id'].values
        if len(msms0_ids) > 1:
            interval_list = msms0_ids[1:] - msms0_ids[:-1]
            interval_list_ex_1 = [x for x in interval_list if x != 1]
            # 如果intervals全为1
            if len(interval_list_ex_1) == 0:
                interval = 1
            else:
                first_val = interval_list_ex_1[0]
                if all(x == first_val for x in interval_list_ex_1):
                    interval = first_val
                else:
                    raise ValueError(f"除了1以外的intervals不一致: {interval_list_ex_1}")
        else:
            interval = 1
        return interval

    def get_scan_range(self, im_range: tuple[float, float]):
        im_min, im_max = im_range
        bin_index_min = int(im_min / self.im_bin_size)
        bin_index_max = int(im_max / self.im_bin_size)
        if bin_index_min < 0:
            bin_index_min = 0
        if bin_index_max >= len(self.im_bin_list):
            bin_index_max = len(self.im_bin_list) - 1
        scan_index_min = self.im_bin_list[bin_index_min][0]
        scan_index_max = self.im_bin_list[bin_index_max][1]
        if scan_index_max == -1:
            scan_index_max = 0
        if scan_index_max == -1:
            scan_index_max = len(self.mobility_list) - 1

        for i in range(scan_index_min, scan_index_max + 1):
            if self.mobility_list[i] < im_min:
                scan_index_min = i
            else:
                break

        for i in range(scan_index_max, scan_index_min - 1, -1):
            if self.mobility_list[i] > im_max:
                scan_index_max = i
            else:
                break

        if self.im_increase:
            result_index_min = scan_index_min
            result_index_max = scan_index_max
        else:
            result_index_min = len(self.mobility_list) - 1 - scan_index_max
            result_index_max = len(self.mobility_list) - 1 - scan_index_min

        return (result_index_min, result_index_max)

    def get_frame_ids(self, rt_range: tuple[float, float], im_range: tuple[float, float], precursor_mz: float):
        rt_min, rt_max = rt_range
        filtered_df = self.frame_df[(self.frame_df['Time'] >= rt_min) & (self.frame_df['Time'] <= rt_max)]
        if precursor_mz <= 0: # for ms1
            result_df = filtered_df[filtered_df['MsMsType'] == 0]
            frame_ids = result_df['Id'].values
        else: # for ms2
            scan_min, scan_max = self.get_scan_range(im_range)
            result_df = filtered_df[(filtered_df['MsMsType'] != 0)]
            join_df = pd.merge(result_df, self.fragment_frame_df, left_on='Id', right_on='Frame', how='left')
            result_df = join_df[(join_df['IsolationMzMin'] <= precursor_mz) & (join_df['IsolationMzMax'] >= precursor_mz)]
            result_df = result_df[(result_df['ScanNumBegin'] <= scan_min) | (result_df['ScanNumEnd'] >= scan_max)]
            frame_ids = result_df['Id'].values
        return frame_ids

    def get_rt_list(self, frame_ids: list[int]) -> list[float]:
        rt_list = self.frame_df[self.frame_df['Id'].isin(frame_ids)]['Time'].tolist()
        return rt_list
