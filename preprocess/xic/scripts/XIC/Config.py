"""One extraction task. Resolve paths without opening the raw spectra."""
from dataclasses import dataclass
import math
import os
from pathlib import Path

import yaml

from .RTWindow import validate_jitter


def _section(values, name, allowed):
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a YAML mapping")
    unknown = values.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown keys in {name}: {', '.join(map(str, unknown))}")
    return values


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value.strip()


@dataclass(frozen=True)
class XICConfig:
    config_path: str
    dirs: tuple[str, ...]
    work_dir: str
    metadata: tuple[str, ...]
    output_dir: str
    output_suffix: str
    filter: str
    meta_type: str = "parquet"
    project_id: str | None = None
    is_tims: bool = False
    threads: int = 16
    ppm_tolerance: float = 25.0
    rt_bin_size: float = 1.0
    ms1_pairing: str = "previous"
    ms1_max_gap_sec: float = 0.0
    rt_jitter_enabled: bool = False
    rt_jitter_ratio: float = 0.1
    rt_jitter_seed: int = 42

    def __post_init__(self):
        if self.project_id is not None:
            _text(self.project_id, "Input.project_id")
        if not isinstance(self.is_tims, bool):
            raise ValueError("Input.is_tims must be true or false")
        if self.filter not in ("all", "target", "decoy"):
            raise ValueError("Extraction.filter must be all, target or decoy")
        if type(self.threads) is not int or self.threads < 1:
            raise ValueError("General.threads must be a positive integer")
        for name in ("ppm_tolerance", "rt_bin_size", "ms1_max_gap_sec"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Extraction.{name} must be finite and nonnegative")
            if value == 0 and name != "ms1_max_gap_sec":
                raise ValueError(f"Extraction.{name} must be positive")
        if self.ms1_pairing not in ("none", "previous"):
            raise ValueError("Extraction.ms1_pairing must be none or previous")
        if self.is_tims and self.ms1_pairing != "none":
            raise ValueError("TIMS requires ms1_pairing: none")
        validate_jitter(self.rt_jitter_enabled, self.rt_jitter_ratio, self.rt_jitter_seed)

    @classmethod
    def from_file(cls, path):
        path = Path(path).absolute()
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError(f"Expected a YAML configuration: {path}")
        data = _section(yaml.safe_load(path.read_text(encoding="utf-8")), str(path),
                        {"General", "Input", "Extraction"})
        general = _section(data.get("General"), "General", {"threads", "output_dir"})
        files = _section(data.get("Input"), "Input", {
            "dirs", "work_dir", "library", "report", "format", "project_id", "is_tims",
        })
        params = _section(data.get("Extraction"), "Extraction", {
            "filter", "output_suffix", "ppm_tolerance", "rt_bin_size", "ms1_pairing",
            "ms1_max_gap_sec", "rt_jitter_enabled", "rt_jitter_ratio", "rt_jitter_seed",
        })
        dirs = files.get("dirs")
        if not isinstance(dirs, list) or not dirs:
            raise ValueError("Input.dirs must be a nonempty list of raw directories")
        fmt = files.get("format", "parquet")
        report = _text(files.get("report"), "Input.report")
        if fmt == "parquet":
            metadata = (_text(files.get("library"), "Input.library"), report)
        elif fmt in ("diann-1.7-info", "diann-1.7-out"):
            if files.get("library") is not None:
                raise ValueError(f"{fmt} only takes Input.report")
            metadata = (report,)
        else:
            raise ValueError(f"Unsupported Input.format: {fmt}")
        suffix = _text(params.get("output_suffix"), "Extraction.output_suffix")
        if "/" in suffix or "\\" in suffix or suffix.endswith(".parquet"):
            raise ValueError("output_suffix must not include directories or .parquet")
        params["output_suffix"] = suffix
        params["filter"] = _text(params.get("filter"), "Extraction.filter")
        output = _text(general.get("output_dir"), "General.output_dir")
        # Preserve raw aliases for RT jitter and source identity.
        return cls(
            config_path=str(path),
            dirs=tuple(os.path.abspath(path.parent / _text(d, "Input.dirs")) for d in dirs),
            work_dir=_text(files.get("work_dir", "."), "Input.work_dir"),
            metadata=metadata, meta_type=fmt, project_id=files.get("project_id"),
            is_tims=files.get("is_tims", False),
            output_dir=os.path.abspath(path.parent / output),
            threads=general.get("threads", 16), **params,
        )
