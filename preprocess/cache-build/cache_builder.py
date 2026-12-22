"""Plan a deterministic raw-support cache build and validate inputs before writing."""
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from raw_support import SPLIT_SALT, contract_from_args
from raw_support_cache import build, check_input
from raw_support_parallel import positive_setting, settings
from validation import tokenizers, validate_vocab_contract


class CacheBuilder:
    def __init__(self, args, max_rows=None):
        contract_from_args(args)
        settings(args)
        if args.get_config("Database", "data_type", "parquet") != "parquet":
            raise ValueError("CacheBuilder requires Parquet")
        self.args = args
        self.input_path = Path(args.get_config("Database", "file_path"))
        self.cache_dir = Path(args.get_config("Database", "cache_dir"))
        self.batch_size = int(args.get_config("Database", "read_batch_size", 4096))
        self.chunk_size = int(args.get_config("Database", "cache_chunk_size", 50000))
        ratios = args.get_config("Database", "split_ratio")
        self.ratios = [float(x) for x in (ratios.split(",") if isinstance(ratios, str) else ratios)]
        self.salt = str(args.get_config("Database", "split_salt", SPLIT_SALT))
        self.max_rows = max_rows
        self.workers = positive_setting(args, "process_workers", 1)
        self.max_in_flight = positive_setting(args, "max_in_flight", self.workers * 2)
        self.max_writes = positive_setting(args, "max_pending_writes", 4)
        self.native_threads = positive_setting(args, "native_threads", 1)
        self.progress_interval = positive_setting(args, "progress_interval_seconds", 5, integer=False)
        if self.batch_size <= 0 or self.chunk_size <= 0:
            raise ValueError("read_batch_size and cache_chunk_size must be positive")
        if self.max_rows is not None and self.max_rows <= 0:
            raise ValueError("max_rows must be positive")
        if len(self.ratios) != 3 or any(x < 0 for x in self.ratios) or not np.isclose(sum(self.ratios), 1):
            raise ValueError("split_ratio must contain train/val/test ratios summing to 1")
        self.peptide, self.modification = tokenizers(args)
        validate_vocab_contract(args, self.peptide, self.modification)

    def _plan(self, files):
        inventory, tasks, planned = [], [], 0
        for path in files:
            parquet = pq.ParquetFile(path)
            check_input(parquet.schema_arrow, self.args)
            rows = parquet.metadata.num_rows
            inventory.append({"file": path.name, "rows": rows,
                              "size_bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns})
            count = rows if self.max_rows is None else min(rows, self.max_rows - planned)
            if count > 0:
                tasks.append((len(tasks), str(path), count))
                planned += count
            if self.max_rows is not None and planned >= self.max_rows:
                break
        return inventory, tasks, planned

    def build(self):
        if not self.input_path.is_dir():
            raise ValueError(f"Missing input directory: {self.input_path}")
        files = sorted(self.input_path.glob("*.parquet"))
        if not files:
            raise ValueError("No raw Parquet files")
        if self.cache_dir.exists() and any(self.cache_dir.iterdir()):
            raise FileExistsError(f"Output is nonempty; select a new cache_dir: {self.cache_dir}")
        source_inventory, tasks, planned = self._plan(files)
        if not tasks:
            raise ValueError("No accepted rows")
        return build(self, source_inventory, tasks, planned)
