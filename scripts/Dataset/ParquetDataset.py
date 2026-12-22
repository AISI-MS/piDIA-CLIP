"""Stream worker-owned, complete mini-batches from the v3.3 Parquet cache."""
import bisect
import json
import logging
from pathlib import Path
import random

import pyarrow.parquet as pq
import torch.distributed as dist
from torch.utils.data import IterableDataset, get_worker_info

from cache_api import SPLIT_SALT, raw_support_schema, validation
from DIAModel.RawSupportContract import VERSION, validate_model_config
from .RawSupportBatch import RawBatchEncoder, join_batches, select_rows, slice_rows


def validate_manifest(args, manifest):
    validate_model_config(args)
    contract = args.get_config("Model", "raw_support_contract")
    if (manifest.get("status") != "passed" or manifest.get("version") != VERSION
            or manifest.get("raw_support_contract") != contract):
        raise ValueError("Incomplete or incompatible raw-support cache")
    if manifest.get("split_salt") != SPLIT_SALT or manifest.get("split_entity") != "unmodified_peptide":
        raise ValueError("Incompatible peptide split in cache manifest")
    peptide, modification = validation.tokenizers(args)
    validation.validate_vocab_contract(args, peptide, modification)
    for key, expected in (("peptide_vocab", peptide.id_to_token),
                          ("modification_vocab", modification.id_to_token),
                          ("rt_dim", args.get_config("Model", "rt_dim")),
                          ("ion_num", args.get_config("Model", "ion_num"))):
        if manifest.get(key) != expected:
            raise ValueError(f"Training/cache contract mismatch: {key}")
    return contract


class ParquetDataset:
    """Plan an equal number of full batches per rank and worker."""

    def __init__(self, args, split):
        self.args = args
        self.split = split
        self.epoch = 0
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1
        self.workers = max(1, int(args.get_config("Database", "num_workers", 0)))
        self.batch_size = int(args.get_config("Database", "per_device_batch_size"))
        self.read_batch = int(args.get_config("Database", "read_batch_size", 4096))
        self.padding_token = args.get_config("Database", "padding_token")
        if self.batch_size <= 0 or self.read_batch <= 0:
            raise ValueError("Batch sizes must be positive")

        cache = Path(args.get_config("Database", "cache_dir"))
        path = cache / "manifest.json"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run preprocess/cache-build/build_cache.py before training.")
        manifest = json.loads(path.read_text())
        contract = validate_manifest(args, manifest)
        self.read_columns = raw_support_schema.read_columns(contract)
        self.groups = []
        self.ends = []
        total = 0
        for shard in manifest["shards"]:
            if shard["split"] != split:
                continue
            path = cache / shard["file"]
            with pq.ParquetFile(path) as parquet:
                # The schema includes the RT scalar type, units and delta definition.
                raw_support_schema.validate_read_schema(parquet.schema_arrow, contract)
                if parquet.metadata.num_rows != shard["rows"]:
                    raise ValueError(f"Cache row count changed: {path}")
                for group in range(parquet.num_row_groups):
                    count = parquet.metadata.row_group(group).num_rows
                    self.groups.append((str(path), group, count))
                    total += count
                    self.ends.append(total)

        self.quota = total // (self.world * self.workers * self.batch_size) * self.batch_size
        limit = args.get_config("Database", "max_samples_per_rank")
        if limit is not None:
            self.quota = min(self.quota, int(limit) // (self.workers * self.batch_size) * self.batch_size)
        if self.quota <= 0:
            raise ValueError(f"{split}: {total} rows or max_samples_per_rank={limit} cannot fill "
                             f"{self.world} ranks x {self.workers} workers x batch {self.batch_size}")
        self.rank_rows = self.quota * self.workers
        logging.info("%s rank=%d rows=%d batches=%d workers=%d unused_global_rows=%d",
                     split, self.rank, self.rank_rows, self.rank_rows // self.batch_size, self.workers,
                     total - self.rank_rows * self.world)

    def __len__(self):
        return self.rank_rows

    def batch_view(self):
        return ArrowBatchView(self)

    def iter_encoded(self):
        worker = get_worker_info()
        worker_id = worker.id if worker else 0
        slots = list(range(self.world * self.workers))
        rng = random.Random(self.args.get_config("General", "seed", 2025) + self.epoch)
        if self.split == "train":
            rng.shuffle(slots)
        slot = slots[self.rank * self.workers + worker_id]
        start, remaining = slot * self.quota, self.quota
        index = bisect.bisect_right(self.ends, start)
        offset = start - (self.ends[index - 1] if index else 0)
        encoder = RawBatchEncoder(self.args)
        opened_path, parquet = None, None
        try:
            while remaining:
                path, group, count = self.groups[index]
                if path != opened_path:
                    if parquet is not None:
                        parquet.close()
                    parquet = pq.ParquetFile(path)
                    opened_path = path
                take = min(remaining, count - offset)
                skipped = consumed = 0
                for batch in parquet.iter_batches(batch_size=self.read_batch, row_groups=[group],
                                                  columns=self.read_columns):
                    end = skipped + batch.num_rows
                    if end <= offset:
                        skipped = end
                        continue
                    begin = max(0, offset - skipped)
                    length = min(batch.num_rows - begin, take - consumed)
                    encoded = encoder(batch.slice(begin, length))
                    if self.split == "train" and self.args.get_config("Database", "shuffle", True):
                        order = list(range(length))
                        rng.shuffle(order)
                        encoded = select_rows(encoded, order)
                    yield encoded
                    consumed += length
                    skipped = end
                    if consumed == take:
                        break
                if consumed != take:
                    raise ValueError(f"Short Parquet row span: {path} group {group}")
                remaining -= consumed
                index += 1
                offset = 0
        finally:
            if parquet is not None:
                parquet.close()


class ArrowBatchView(IterableDataset):
    """Batch across row-group boundaries without dropping partial reads."""

    def __init__(self, source):
        self.source = source

    def set_epoch(self, epoch):
        self.source.epoch = epoch

    def __len__(self):
        return len(self.source) // self.source.batch_size

    def __iter__(self):
        size = self.source.batch_size
        parts, pending = [], 0
        for encoded in self.source.iter_encoded():
            pos, count = 0, len(encoded["label"])
            while pos < count:
                take = min(size - pending, count - pos)
                parts.append(slice_rows(encoded, pos, pos + take))
                pos += take
                pending += take
                if pending == size:
                    yield join_batches(parts, self.source.padding_token)
                    parts, pending = [], 0
        if parts:
            raise RuntimeError("Training worker produced an incomplete planned batch")
