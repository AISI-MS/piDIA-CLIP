"""YAML settings for the v3.3 training pipeline."""
from copy import deepcopy
from pathlib import Path

import yaml

from cache_api import SPLIT_SALT, contract_from_args
from DIAModel.RawSupportContract import ARCHITECTURE, FEATURE_CONTRACT, SHAPE_RELIABILITY


class Args:
    def __init__(self, config_path):
        path = Path(config_path).resolve()
        self.config_path = str(path)
        self.config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(self.config, dict):
            raise ValueError("Expected a YAML mapping")
        for section in ("General", "Database", "Model", "Train", "Loss"):
            if not isinstance(self.config.get(section), dict):
                raise ValueError(f"Missing or invalid section: {section}")

        # Resolve project paths independently of the shell's working directory.
        for section in ("Database", "Train", "Logging", "Model"):
            for key, value in self.config.get(section, {}).items():
                if isinstance(value, str) and (key.endswith(("_path", "_dir")) or key == "logdir"):
                    self.config[section][key] = str((path.parent.parent / value).resolve())

        db = self.config["Database"]
        if db.get("data_type", "parquet") != "parquet" or db.get("loader_backend", "arrow_batch") != "arrow_batch":
            raise ValueError("Training reads the v3.3 Parquet cache with the Arrow loader")
        if db.get("split_salt", SPLIT_SALT) != SPLIT_SALT:
            raise ValueError("Incompatible peptide split in training configuration")
        model = self.config["Model"]
        if model.get("architecture", ARCHITECTURE) != ARCHITECTURE:
            raise ValueError("Incompatible v3.3 model configuration")

        # The v3.3 definitions are built in. Older YAML files named an external copy.
        model.pop("evidence_contract_path", None)
        # Old snapshots carry these fields inline. Reject inconsistent settings
        # instead of silently substituting different inputs at resume time.
        expected = {
            "feature_contract": deepcopy(FEATURE_CONTRACT),
            "raw_support_contract": contract_from_args(self),
            "shape_reliability": deepcopy(SHAPE_RELIABILITY),
        }
        for key, value in expected.items():
            if model.get(key, value) != value:
                raise ValueError(f"Incompatible Model.{key}")
            model[key] = value

    def get_config(self, section, option, default=None):
        current = self.config.get(section, {})
        for part in option.split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return current
