import logging
import os
from .LibraryMetadata import ANNOTATION_COLUMNS, FRAGMENT_FIELDS, SOURCE_FIELDS
import pandas as pd
import numpy as np
from .QualityInfo import add_qvalue
from .RTInfo import RT_FIELDS, add_rt_info, attach_rt_info
from typing import List, Dict, Any

class DIANNParquetReader:
    """DIA-NN parquet 结果读取和解析类"""
    def __init__(self):
        self.df = None

    def read(self, lib_path: str, report_path: str) -> pd.DataFrame:
        """读取DIA-NN parquet结果文件并处理数据

        参数:
            lib_path: parquet文件路径
            report_path: parquet文件路径

        返回:
            处理后的DataFrame
        """

        def _read_df(file_path: str) -> pd.DataFrame:
            if file_path.endswith('.parquet'):
                return pd.read_parquet(file_path)
            elif file_path.endswith('.tsv'):
                return pd.read_csv(file_path, sep='\t')
            else:
                raise ValueError("file_path must be a parquet or tsv file")

        lib_df = _read_df(lib_path)
        report_df = add_rt_info(add_qvalue(_read_df(report_path)))
        for run_column in ('Run', 'Run.Index', 'File.Name'):
            if run_column in report_df and report_df[run_column].nunique(dropna=False) > 1:
                raise ValueError("DIA-NN report contains multiple runs; supply a single-run report")


        # 只保留需要的列
        lib_needed_columns = ['Precursor.Id', 'Decoy', 'RT', 'IM', 'Precursor.Mz', 'Product.Mz', 'Relative.Intensity']
        missing_columns = [name for name in lib_needed_columns if name not in lib_df.columns]
        if missing_columns:
            raise ValueError(f"Library {lib_path} is missing required columns: {missing_columns}")
        # Absolute file path + original zero-based transition row index is the
        # source identity. Capture it BEFORE joining/grouping, including duplicates.
        for output, source in ANNOTATION_COLUMNS.items():
            lib_df[output] = lib_df[source] if source in lib_df else None
        lib_df['frag_library_row_index'] = np.arange(len(lib_df), dtype=np.int64)
        lib_df = lib_df[lib_needed_columns + list(FRAGMENT_FIELDS)].copy()
        values = pd.to_numeric(lib_df['Relative.Intensity'], errors='coerce')
        valid = (values.between(0, np.finfo(np.float32).max) & np.isfinite(values)).fillna(False)
        if not valid.all():
            logging.warning('%d invalid library transition intensities in %s; writing null',
                            (~valid).sum(), lib_path)
        lib_df['Relative.Intensity'] = values.where(valid).astype('float32')
        lib_df = lib_df.rename(columns={
            'RT': 'iRT',
            'IM': 'iIM'
        })

        # 只保留需要的列
        report_needed_columns = ['Precursor.Id', 'Decoy', 'RT', 'IM', 'RT.Start', 'RT.Stop']
        if not all(col in report_df.columns for col in report_needed_columns):
            raise ValueError(f"report_path must contain the following columns: {report_needed_columns}")
        merge_keys = ['Precursor.Id']
        if 'Decoy' in report_df:
            merge_keys.append('Decoy')
        quality_columns = list(dict.fromkeys(report_needed_columns + merge_keys + ['diann_qvalue'] + RT_FIELDS))
        quality_df = report_df[quality_columns].copy()
        # Bind mixed-version candidates to their own label and peak window.
        report_df = report_df[report_needed_columns].drop_duplicates()

        # 合并lib和rt_report文件
        lib_df = pd.merge(lib_df, report_df, on=['Precursor.Id', 'Decoy'], how='left')

        # 只保留需要的列
        needed_columns = ['Precursor.Id', 'Decoy', 'RT', 'iRT', 'iIM', 'IM', 'RT.Start', 'RT.Stop', 'Precursor.Mz', 'Product.Mz', 'Relative.Intensity']
        if not all(col in lib_df.columns for col in needed_columns):
            raise ValueError(f"lib_path must contain the following columns: {needed_columns}")
        lib_df = lib_df[needed_columns + list(FRAGMENT_FIELDS)].copy()

        lib_df = lib_df.rename(columns={
            'Precursor.Id': 'pr_id',
            'Decoy': 'decoy',
            'RT': 'rt',
            'iRT': 'irt',
            'iIM': 'iIM',
            'IM': 'IM',
            'RT.Start': 'rt_start',
            'RT.Stop': 'rt_stop',
            'Precursor.Mz': 'precursor_mz',
            'Product.Mz': 'fragment_mz',
            'Relative.Intensity': 'frag_lib_rel_intensity'
        })

        lib_df = lib_df.groupby(['pr_id', 'decoy', 'rt', 'irt', 'iIM', 'IM', 'rt_start', 'rt_stop', 'precursor_mz'], dropna=False).agg(
            fragment_mz=('fragment_mz', lambda mz: ','.join(map(str, mz))),
            frag_lib_rel_intensity=('frag_lib_rel_intensity', list),
            **{name: (name, list) for name in FRAGMENT_FIELDS},
        ).reset_index()

        # Attach Q-values only after legacy grouping, matching report identity AND window.
        quality_df = quality_df.rename(columns={
            'Precursor.Id': 'pr_id', 'Decoy': 'decoy', 'RT': 'rt',
            'RT.Start': 'rt_start', 'RT.Stop': 'rt_stop',
        })
        quality_keys = ['pr_id', 'rt', 'IM', 'rt_start', 'rt_stop']
        if 'decoy' in quality_df:
            quality_keys.insert(1, 'decoy')
        else:
            # Without report Decoy, a shared target/decoy ID has no reliable Q-value.
            ambiguous = lib_df.groupby('pr_id')['decoy'].nunique()
            quality_df.loc[quality_df['pr_id'].isin(ambiguous[ambiguous > 1].index), 'diann_qvalue'] = float('nan')
        # Repeated report identities are valid in some DIA-NN 2.3.2 outputs.
        # Keep the extraction join unchanged; collapse only the quality lookup.
        quality_lookup = quality_df[quality_keys + ['diann_qvalue']].copy()
        distinct_values = quality_lookup.groupby(quality_keys, dropna=False)['diann_qvalue'].transform('nunique', dropna=False)
        ambiguous = distinct_values > 1
        if ambiguous.any():
            ambiguous_keys = quality_lookup.loc[ambiguous, quality_keys].drop_duplicates()
            logging.warning('%s report identity/window groups have conflicting Q-values; diann_qvalue is null',
                            len(ambiguous_keys))
            quality_lookup.loc[ambiguous, 'diann_qvalue'] = float('nan')
        quality_lookup = quality_lookup.drop_duplicates(quality_keys)
        lib_df = lib_df.merge(quality_lookup,
                              on=quality_keys, how='left', sort=False, validate='many_to_one',
                              indicator='_quality_match')
        unmatched = (lib_df['_quality_match'] == 'left_only').sum()
        if unmatched:
            logging.warning('%s legacy records have no matching report identity/window; diann_qvalue is null', unmatched)
        lib_df = lib_df.drop(columns='_quality_match')
        lib_df = attach_rt_info(lib_df, quality_df, quality_keys)

        # 解析肽段ID，提取序列和电荷
        peptide_info = [self._parse_peptide_id(pid) for pid in lib_df['pr_id']]
        lib_df['peptide'] = [info[0] for info in peptide_info]
        lib_df['charge'] = [info[1] for info in peptide_info]

        #转化标签
        lib_df['label'] = lib_df['decoy'].apply(lambda x: 1 if x == 0 else 0)

        lib_df['source_decoy'] = lib_df['decoy']
        lib_df['library_source_path'] = os.path.abspath(lib_path)
        lib_df['report_source_path'] = os.path.abspath(report_path)
        # An aggregated record can come from multiple report rows; do not invent
        # a single report row identity. Library transition row IDs remain exact.
        lib_df['source_report_row_index'] = None
        self.df = lib_df[['label', 'peptide', 'charge', 'precursor_mz', 'rt', 'irt', 'iIM', 'IM', 'rt_start', 'rt_stop', 'fragment_mz', 'frag_lib_rel_intensity', 'diann_qvalue'] + RT_FIELDS + list(FRAGMENT_FIELDS) + list(SOURCE_FIELDS)]

        return self.df

    def get_all_peptide_info(self) -> pd.DataFrame:
        """获取所有肽段信息"""
        if self.df is None:
            raise ValueError("请先调用read方法读取数据")
        return self.df

    def _parse_peptide_id(self, peptide_id: str) -> tuple:
        """解析肽段ID，提取序列和电荷"""
        # 假设格式为 "序列+电荷"，如 "AAAAAAAAAAAAAAAGAGAGAK3"
        charge_str = ''
        for char in peptide_id[::-1]:
            if char.isdigit():
                charge_str += char
            else:
                break
        charge = int(charge_str[::-1])
        sequence = peptide_id[:-len(charge_str)]
        return sequence, charge