"""Rank-zero resolved config archives and an atomic latest copy at the output root."""
from datetime import datetime
import logging
import os
from pathlib import Path
import tempfile
from uuid import uuid4
import yaml

def save_training_config(args, rank=0):
    if rank != 0:
        return None
    explicit_dir = args.get_config("Train", "config_save_dir")
    result_path = args.get_config("Train", "save_model_path") or args.get_config("Train", "save_result_path")
    if not explicit_dir and not result_path:
        raise ValueError("Config snapshot requires Train.config_save_dir or a model/result output path")
    output = Path(explicit_dir) if explicit_dir else Path(result_path).parent
    output.mkdir(parents=True, exist_ok=True)
    history = output / "configs"
    history.mkdir(exist_ok=True)
    # Save resolved vocab paths and feature definitions with every experiment.
    extension = ".yaml"
    content = yaml.safe_dump(args.config, sort_keys=False).encode("utf-8")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    latest = output / "train.yaml"
    if latest.is_file() and not any(history.glob("train_*")):
        previous = history / f"train_previous_{stamp}_{uuid4().hex[:8]}{extension}"
        with previous.open("xb") as stream:
            stream.write(latest.read_bytes())
    archive = history / f"train_{stamp}_{uuid4().hex[:8]}{extension}"
    with archive.open("xb") as stream:
        stream.write(content)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output, prefix=".train-config-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        os.replace(temporary, latest)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    logging.info("Training config saved: %s; run archive: %s", latest, archive)
    return archive
