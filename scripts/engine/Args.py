from pathlib import Path
import configparser
import yaml

class Args:
    def __init__(self, config_path):
        self.config_path = str(Path(config_path).resolve())
        path = Path(self.config_path)
        if path.suffix in (".yaml", ".yml"):
            self.config = yaml.safe_load(path.read_text()) or {}
        else:
            legacy = configparser.ConfigParser()
            legacy.read(path)
            def value(text):
                if text.lower() in ("true", "false"):
                    return text.lower() == "true"
                try:
                    return float(text) if any(c in text for c in ".eE") else int(text)
                except ValueError:
                    return text
            self.config = {s: {k: value(v) for k, v in legacy[s].items()} for s in legacy.sections()}
        if not isinstance(self.config, dict):
            raise ValueError("Config must contain a YAML mapping")
        for section in self.config:
            if not isinstance(self.config[section], dict):
                raise ValueError(f"Config section {section} must be a mapping")
        base = Path(__file__).resolve().parent
        for section in ("Database", "Train", "Logging", "Model", "General", "Infer", "Preprocess", "Refinement"):
            for key, val in self.config.get(section, {}).items():
                if key.endswith("_path") or key.endswith("_dir") or key == "logdir":
                    def resolve(value):
                        if not isinstance(value, str) or not value:
                            return value
                        if ";" in value:
                            return ";".join(resolve(item.strip()) for item in value.split(";"))
                        p = Path(value).expanduser()
                        if not p.is_absolute():
                            p = base / value
                        return str(p.resolve())
                    self.config[section][key] = [resolve(v) for v in val] if isinstance(val, list) else resolve(val)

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
