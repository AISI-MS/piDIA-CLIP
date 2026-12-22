"""Bounded multiprocessing staging and deterministic raw-support publication."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from datetime import datetime, timezone
import hashlib
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import yaml
from preprocessor import Preprocessor
from raw_support import VERSION, contract_from_args
from raw_support_schema import STORAGE_LAYOUT, schema, validate_record
from raw_support_parallel import OrderedStagePool, settings as parallel_settings, split_tasks
import xicv8_info

log = logging.getLogger(__name__)


def check_input(source, args):
    from intensity_info import check_input as check_intensity_input
    from rt_metadata import validate_source_rt_schema
    check_intensity_input(source, compact=True)
    validate_source_rt_schema(source)
    xicv8_info.check_input(source)
    required = {p+s for p in ("pre", "frag") for s in ("_chrom", "_mz", "_RT", "_ppm", "_match_valid", "_scan_id")}
    required |= {"ms1_pair_valid", "ms1_pairing", "ms1_ms2_delta_rt_sec", "frag_isolation_lower_mz", "frag_isolation_upper_mz", "frag_lib_rel_intensity"}
    for fields in contract_from_args(args)["scan_identity_extra_fields"].values():
        required.update(fields)
    if required - set(source.names):
        raise ValueError(f"Missing raw-support input fields: {sorted(required-set(source.names))}")


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage(task, *, args, staging, salt, ratios, batch_size):
    idx, name, limit = task["idx"], task["name"], task["limit"]
    start = time.perf_counter()
    src = Path(name)
    source = pq.ParquetFile(src)
    check_input(source.schema_arrow, args)
    contract = contract_from_args(args)
    expected = schema(contract).append(pa.field("split_index", pa.int8()))
    dest = Path(staging) / f"task-{idx:05d}.arrow"
    audit_path = Path(staging).parent / "audit" / f"task-{idx:05d}.jsonl"
    audit_path.parent.mkdir(exist_ok=True)
    processor = Preprocessor(args)
    stats = dict(file=src.name, inspected=0, accepted=0, rejected=0,
                 source_id=task["source_id"], source_row_start=task["start"], worker_pid=os.getpid())
    reasons, warnings = Counter(), Counter()
    with pa.OSFile(str(dest)+".partial", "wb") as sink, audit_path.with_suffix(".partial").open("w") as audit, ipc.new_file(sink, expected) as writer:
        for batch in source.iter_batches(batch_size=batch_size, row_groups=task["row_groups"], use_threads=False):
            offset = stats["inspected"]
            frame = batch.slice(0, min(limit-offset, len(batch))).to_pandas()
            frame.index = range(task["start"]+offset, task["start"]+offset+len(frame))
            frame["_source_file"] = src.name
            processor.data_chunk = frame
            rows = processor.preprocess()
            for event in processor.audit:
                audit.write(json.dumps(event, allow_nan=False) + "\n")
                if event["status"] == "rejected":
                    reasons[event["reason"]] += 1
                    stats["rejected"] += 1
                else:
                    warnings.update({k: v for k, v in event.items() if isinstance(v, int) and k != "source_record_id"})
            records = rows.to_dict("records")
            for row in records:
                entity = "".join(processor.peptide_tokenizer.id_to_token[i] for i in row["peptide_ids"][1:-1])
                value = int.from_bytes(hashlib.sha256((salt+":"+entity).encode()).digest()[:8], "big") / 2**64
                row["split_index"] = 0 if value < ratios[0] else 1 if value < sum(ratios[:2]) else 2
                # Pandas nullable scalar conversion must never write NaN RT/qvalue.
                for key in ("diann_qvalue", "rt_delta_min"):
                    if row[key] is not None and np.isnan(row[key]):
                        row[key] = None
            if records:
                writer.write_table(pa.Table.from_pylist(records, schema=expected))
            stats["inspected"] += len(frame)
            stats["accepted"] += len(records)
            if stats["inspected"] == limit:
                break
    if stats["inspected"] != limit or stats["accepted"] + stats["rejected"] != limit:
        raise ValueError("Input/accepted/rejected count disagreement")
    Path(str(dest)+".partial").replace(dest)
    audit_path.with_suffix(".partial").replace(audit_path)
    stats.update(rejection_counts=dict(reasons), audit_counts=dict(warnings), seconds=time.perf_counter()-start,
                 audit_file=str(audit_path.relative_to(Path(staging).parent)), audit_sha256=_hash(audit_path))
    return str(dest), stats


def safe_take(table, indices):
    # PyArrow 25.0.1 reproducer: take() on a sliced nested fixed-size-list
    # corrupts values. combine_chunks() alone leaves a single sliced chunk intact.
    # concat_arrays forces zero-offset owned arrays, including nested children.
    owned = pa.Table.from_arrays([pa.concat_arrays(c.chunks) for c in table.columns], schema=table.schema)
    return owned.take(indices)


def persist(parts, path, split, seed, shuffle, contract):
    table = pa.concat_tables(parts)
    if shuffle:
        table = safe_take(table, np.random.default_rng(seed).permutation(len(table)))
    tmp = path.with_suffix(".partial")
    pq.write_table(table, tmp, compression="zstd", row_group_size=1024)
    # Release the input handle before renaming the validated shard on Windows.
    with pq.ParquetFile(tmp) as pf:
        if not pf.schema_arrow.equals(schema(contract), check_metadata=True) or pf.metadata.num_rows != len(table):
            raise ValueError("Written shard schema/row count mismatch")
        # Re-read each final shard before publication, not just its footer.
        totals = Counter()
        for batch in pf.iter_batches(batch_size=128):
            for row in batch.to_pylist():
                validate_record(row, contract)
                for p in ("precursor", "fragment"):
                    for k in ("acq_count", "known_count", "hit_count", "ppm_count"):
                        totals[p+"_"+k] += int(np.asarray(row[p+"_"+k]).sum())
    info = dict(file=path.name, split=split, rows=len(table), sha256=_hash(tmp), size_bytes=tmp.stat().st_size,
                uncompressed_bytes=table.nbytes, support_totals=dict(totals))
    tmp.replace(path)
    return info


def persist_staged(stage_path, path, split, seed, shuffle, contract):
    """Pass paths to writers, not hundreds of MB of Python/Arrow objects via IPC."""
    start = time.perf_counter()
    with pa.OSFile(str(stage_path), "rb") as source:
        table = ipc.open_file(source).read_all()
    result = persist([table], path, split, seed, shuffle, contract)
    Path(stage_path).unlink()
    result.update(writer_pid=os.getpid(), write_seconds=time.perf_counter()-start)
    return result


def build(builder, inventory, tasks, planned):
    start = time.perf_counter()
    args, cache = builder.args, builder.cache_dir
    contract = contract_from_args(args)
    tuning = parallel_settings(args)
    tasks = split_tasks(tasks, tuning["task_rows"])
    cache.mkdir(parents=True, exist_ok=True)
    staging = cache / ".rawsupport-staging"
    staging.mkdir(exist_ok=False)
    writing = cache / ".rawsupport-writing"
    writing.mkdir(exist_ok=False)
    (cache/"resolved_config.yaml").write_text(yaml.safe_dump(args.config, sort_keys=False))
    variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {k: os.environ.get(k) for k in variables}
    for k in variables:
        os.environ[k] = str(builder.native_threads)
    buffers, sizes, ids = [[], [], []], [0, 0, 0], [0, 0, 0]
    splits = ("train", "val", "test")
    shards, stats, pending = [], [], []
    work = partial(stage, args=args, staging=staging, salt=builder.salt, ratios=builder.ratios, batch_size=builder.batch_size)
    try:
        with OrderedStagePool(tasks, work, builder.workers, builder.max_in_flight,
                              tuning["staging_bytes"], tuning["estimated_bytes_per_row"], builder.progress_interval) as scheduler, \
                ProcessPoolExecutor(max_workers=tuning["write_processes"], mp_context=mp.get_context("spawn")) as writers:
            def flush(i):
                if not sizes[i]:
                    return
                path = cache / f"{splits[i]}_{ids[i]:06d}.parquet"
                transfer = writing / (path.stem + ".arrow")
                table = pa.concat_tables(buffers[i])
                with pa.OSFile(str(transfer)+".partial", "wb") as sink, ipc.new_file(sink, table.schema) as writer:
                    writer.write_table(table)
                Path(str(transfer)+".partial").replace(transfer)
                pending.append(writers.submit(persist_staged, transfer, path, splits[i],
                    [args.get_config("General", "seed", 2025), i, ids[i]], args.get_config("Database", "shuffle", True), contract))
                buffers[i], sizes[i] = [], 0
                ids[i] += 1
                if len(pending) >= builder.max_writes:
                    shards.append(pending.pop(0).result())
            for j in range(len(tasks)):
                filename, stat = scheduler.get(j)
                stats.append(stat)
                # Buffered shards outlive this reader and may be written on another
                # thread. OSFile reads own their buffers; do not queue mmap-backed
                # nested fixed-list arrays after the mapping has been closed.
                with pa.OSFile(filename, "rb") as stream:
                    reader = ipc.open_file(stream)
                    for b in range(reader.num_record_batches):
                        table = pa.Table.from_batches([reader.get_batch(b)])
                        group, table = table["split_index"], table.drop(["split_index"])
                        for i in range(3):
                            sub = table.filter(pc.equal(group, i))
                            offset = 0
                            while offset < len(sub):
                                take = min(builder.chunk_size-sizes[i], len(sub)-offset)
                                buffers[i].append(sub.slice(offset, take))
                                sizes[i] += take
                                offset += take
                                if sizes[i] == builder.chunk_size:
                                    flush(i)
                Path(filename).unlink()
                scheduler.release(j)
                log.info("Raw-support task %d/%d %s row=%d accepted=%d rejected=%d", j+1, len(tasks), stat["file"], stat["source_row_start"], stat["accepted"], stat["rejected"])
            for i in range(3):
                flush(i)
            shards.extend(f.result() for f in pending)
    finally:
        for k, v in previous.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    accepted, rejected = sum(s["accepted"] for s in stats), sum(s["rejected"] for s in stats)
    if accepted + rejected != planned or sum(s["rows"] for s in shards) != accepted:
        raise ValueError("Build totals disagree")
    if not accepted:
        raise ValueError("All records rejected; audit retained, no success manifest")
    reasons, warnings = Counter(), Counter()
    for stat in stats:
        reasons.update(stat["rejection_counts"])
        warnings.update(stat["audit_counts"])
    source_code = {p.name: _hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    expected = schema(contract)
    manifest = dict(status="passed", version=VERSION, storage_layout=STORAGE_LAYOUT, raw_support_contract=contract, built_at_utc=datetime.now(timezone.utc).isoformat(),
        schema=[dict(name=f.name, dtype=str(f.type)) for f in expected],
        schema_sha256=hashlib.sha256(expected.serialize().to_pybytes()).hexdigest(), source_code_sha256=source_code,
        input_rows_inspected=planned, accepted_rows=accepted, rejected_rows=rejected,
        rejection_counts=dict(reasons), audit_counts=dict(warnings), source_counts=stats, sources=inventory,
        smoke_max_rows=builder.max_rows, split_entity="unmodified_peptide", split_salt=builder.salt,
        peptide_vocab=builder.peptide.id_to_token, modification_vocab=builder.modification.id_to_token,
        rt_dim=12, ion_num=12, shards=shards, config_sha256=hashlib.sha256(json.dumps(args.config, sort_keys=True).encode()).hexdigest(),
        build_seconds=time.perf_counter()-start, parallel_runtime=dict(settings=tuning, **scheduler.metrics))
    manifest["storage"] = dict(compressed_bytes=sum(s["size_bytes"] for s in shards), uncompressed_bytes=sum(s["uncompressed_bytes"] for s in shards),
                               audit_bytes=sum((cache/s["audit_file"]).stat().st_size for s in stats))
    staging.rmdir()
    writing.rmdir()
    temp = cache / "manifest.json.partial"
    temp.write_text(json.dumps(manifest, indent=2))
    temp.replace(cache/"manifest.json")
    (cache/"validation_report.json").write_text(json.dumps(dict(status="passed", rows=accepted, rejected_rows=rejected, rejection_counts=dict(reasons)), indent=2))
    return {s+"_files": [str(cache/f["file"]) for f in shards if f["split"] == s] for s in splits}


def validate_cache(cache_dir, args, batch_size=128):
    cache, contract = Path(cache_dir), contract_from_args(args)
    manifest = json.loads((cache/"manifest.json").read_text())
    if manifest["raw_support_contract"] != contract or manifest["version"] != VERSION:
        raise ValueError("Raw-support manifest contract mismatch")
    if manifest["accepted_rows"] + manifest["rejected_rows"] != manifest["input_rows_inspected"]:
        raise ValueError("Manifest counts disagree")
    if sum(manifest["rejection_counts"].values()) != manifest["rejected_rows"]:
        raise ValueError("Reject reason counts disagree")
    expected = {s["file"]: s for s in manifest["shards"]}
    if {p.name for p in cache.glob("*.parquet")} != set(expected):
        raise ValueError("Manifest shard set mismatch")
    counts = {}
    ratios = args.get_config("Database", "split_ratio")
    vocab = manifest["peptide_vocab"]
    for name, info in expected.items():
        pf = pq.ParquetFile(cache/name)
        if not pf.schema_arrow.equals(schema(contract), check_metadata=True) or _hash(cache/name) != info["sha256"]:
            raise ValueError("Shard schema/hash mismatch")
        count = 0
        for batch in pf.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                validate_record(row, contract)
                xicv8_info.validate_record(row, args)
                entity = "".join(vocab[i] for i in row["peptide_ids"][1:-1])
                v = int.from_bytes(hashlib.sha256((manifest["split_salt"]+":"+entity).encode()).digest()[:8], "big") / 2**64
                split = "train" if v < ratios[0] else "val" if v < sum(ratios[:2]) else "test"
                if split != info["split"]:
                    raise ValueError("Peptide split mismatch")
            count += len(batch)
        if count != info["rows"]:
            raise ValueError("Shard row count mismatch")
        counts[name] = count
    for source in manifest["source_counts"]:
        if _hash(cache/source["audit_file"]) != source["audit_sha256"]:
            raise ValueError("Audit sidecar hash mismatch")
    if sum(counts.values()) != manifest["accepted_rows"]:
        raise ValueError("Cache total mismatch")
    return dict(status="passed", rows=sum(counts.values()), files=counts, rejected_rows=manifest["rejected_rows"])
