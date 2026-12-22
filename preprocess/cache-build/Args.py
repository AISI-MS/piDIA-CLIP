"""Read the preprocessing YAML and resolve paths from the parent of configs/."""
from pathlib import Path

import yaml


class Args:
    def __init__(self, config_path):
        path = Path(config_path).resolve()
        self.config_path = str(path)
        self.config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(self.config, dict):
            raise ValueError("Config must contain a YAML mapping")
        for section in self.config:
            if not isinstance(self.config[section], dict):
                raise ValueError(f"Config section {section} must be a mapping")
        for section in ("Database", "Validation"):
            for key, val in self.config.get(section, {}).items():
                if isinstance(val, str) and key.endswith(("_path", "_dir")):
                    if not Path(val).is_absolute():
                        self.config[section][key] = str((path.parent.parent / val).resolve())

    def get_config(self, section, option, default=None):
        current = self.config.get(section, {})
        for part in option.split("."):
            if not isinstance(current, dict):
                return default
            current = next((v for k, v in current.items() if k.lower() == part.lower()), default)
        return current

    def save_config(self):
        if Path(self.config_path).suffix not in (".yaml", ".yml"):
            raise ValueError("Save configuration to a .yaml or .yml file")
        Path(self.config_path).write_text(yaml.safe_dump(self.config, sort_keys=False))

    def set_config(self, section, option, value, is_save=True):
        target = self.config.setdefault(section, {})
        parts = option.split(".")
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
        if is_save:
            self.save_config()
