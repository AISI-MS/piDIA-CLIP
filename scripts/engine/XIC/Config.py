"""Typed, immutable extraction settings; loading raw data belongs to run()."""
from configparser import ConfigParser
from dataclasses import dataclass
import math
import os

from .RTWindow import validate_jitter


@dataclass(frozen=True)
class XICConfig:
    config_path: str
    dirs: tuple[str, ...]
    work_dir: str
    meta_filename: str
    meta_type: str
    out_pkl_type: str
    is_tims: bool = False
    filter: str = 'all'
    threads: int = 1
    ppm_threadhold: float = 30.0
    rt_bin_size: float = 1.0
    rt_jitter_enabled: bool = False
    rt_jitter_ratio: float = 0.10
    rt_jitter_seed: int = 42
    ms1_pairing: str = 'none'
    ms1_max_gap_sec: float = 0.0
    project_id: str | None = None

    def __post_init__(self):
        if self.project_id is not None and (not isinstance(self.project_id, str) or not self.project_id.strip()):
            raise ValueError('project_id must be a nonempty string when supplied')
        if not isinstance(self.dirs, tuple) or not self.dirs or any(
                not isinstance(d, str) or not d.strip() for d in self.dirs):
            raise ValueError('dirs must be a nonempty tuple of directory paths')
        for field in ('work_dir', 'meta_filename', 'out_pkl_type'):
            if not isinstance(getattr(self, field), str) or not getattr(self, field).strip():
                raise ValueError(f'{field} must not be empty')
        if self.meta_type not in ('diann-1.7-info', 'diann-1.7-out', 'diann-2.0-parquet'):
            raise ValueError(f'Unknown type: {self.meta_type}')
        expected = 2 if self.meta_type == 'diann-2.0-parquet' else 1
        names = self.meta_filename.split(',')
        if len(names) != expected or any(not name.strip() for name in names):
            raise ValueError(f'{self.meta_type} requires {expected} metadata file(s)')
        if not isinstance(self.is_tims, bool):
            raise ValueError('is_tims must be a boolean')
        if self.filter not in ('all', 'target', 'decoy'):
            raise ValueError(f'Unknown filter: {self.filter}')
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError('threads must be a positive integer')
        for field in ('ppm_threadhold', 'rt_bin_size'):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{field} must be finite and positive')
        if self.ms1_pairing not in ('none', 'previous'):
            raise ValueError('ms1_pairing must be none or previous')
        if self.is_tims and self.ms1_pairing != 'none':
            raise ValueError('previous MS1 pairing is currently supported for mzML only')
        if isinstance(self.ms1_max_gap_sec, bool) or not isinstance(self.ms1_max_gap_sec, (int, float)) or not math.isfinite(self.ms1_max_gap_sec) or self.ms1_max_gap_sec < 0:
            raise ValueError('ms1_max_gap_sec must be finite and nonnegative; 0 disables the limit')
        validate_jitter(self.rt_jitter_enabled, self.rt_jitter_ratio, self.rt_jitter_seed)

    @classmethod
    def from_file(cls, path):
        path = os.fspath(path)
        parser = ConfigParser()
        with open(path, encoding='utf-8') as stream:
            parser.read_file(stream)
        files = parser['XIC Files']
        params = parser['XIC Parameter'] if parser.has_section('XIC Parameter') else {}
        # Use ConfigParser's explicit converters, including scientific notation.
        def parameter(name, converter, default):
            if name not in params:
                return default
            return getattr(parser, converter)('XIC Parameter', name)

        return cls(
            config_path=path,
            dirs=tuple(d.strip() for d in files['dirs'].split(',')),
            work_dir=files['work_dir'].strip(),
            meta_filename=files['meta_filename'].strip(),
            meta_type=files['meta_type'].strip(),
            out_pkl_type=files['out_pkl_type'].strip(),
            is_tims=parser.getboolean('XIC Files', 'is_tims', fallback=False),
            project_id=files.get('project_id', '').strip() or None,
            filter=params.get('filter', 'all').strip(),
            threads=parameter('threads', 'getint', 1),
            ppm_threadhold=parameter('ppm_threadhold', 'getfloat', 30.0),
            rt_bin_size=parameter('rt_bin_size', 'getfloat', 1.0),
            rt_jitter_enabled=parameter('rt_jitter_enabled', 'getboolean', False),
            rt_jitter_ratio=parameter('rt_jitter_ratio', 'getfloat', 0.10),
            rt_jitter_seed=parameter('rt_jitter_seed', 'getint', 42),
            ms1_pairing=params.get('ms1_pairing', 'none').strip(),
            ms1_max_gap_sec=parameter('ms1_max_gap_sec', 'getfloat', 0.0),
        )
