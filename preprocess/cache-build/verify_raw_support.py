"""Bounded real-data replay, worker determinism, schema and throughput checks.

Usage: python verify_raw_support.py --config configs/cache-build.yaml --output /new/review-dir
Optional --cases points at the saved 20-scene raw XIC JSON. No production cache writes.
"""
import argparse
import copy
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from Args import Args
from cache_builder import CacheBuilder
from preprocessor import Preprocessor
from raw_support import contract_from_args, inference_adapter, RejectRecord
from raw_support_cache import check_input, validate_cache
from raw_support_schema import schema


def equal(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, np.ndarray)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal(x, y)
    elif isinstance(a, (float, np.floating)):
        assert np.isclose(a, b, rtol=1e-6, atol=1e-6), (a, b)
    else:
        assert a == b, (a, b)


def cache_rows(path):
    rows = []
    for p in sorted(Path(path).glob("*.parquet")):
        rows.extend(pq.read_table(p).to_pylist())
    return sorted(rows, key=lambda row: row["sample_id"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases")
    cli = parser.parse_args()
    args = Args(cli.config)
    out = Path(cli.output)
    out.mkdir(parents=True, exist_ok=False)
    contract = contract_from_args(args)
    files = sorted(Path(args.get_config("Database", "file_path")).glob("*.parquet"))
    if not files:
        raise ValueError("Configured raw XIC input directory has no Parquet files")
    report = dict(schema_files=0, schema_rows=0)
    for path in files:
        pf = pq.ParquetFile(path)
        check_input(pf.schema_arrow, args)
        report["schema_files"] += 1
        report["schema_rows"] += pf.metadata.num_rows
    selected = []
    for predicate in (lambda n: ".pos." in n, lambda n: ".infoneg." in n, lambda n: ".t2d." in n):
        selected.append(next(p for p in files if predicate(p.name)))
    source = out / "raw-replay"
    source.mkdir()
    for path in selected:
        pf = pq.ParquetFile(path)
        batch = next(pf.iter_batches(batch_size=128))
        pq.write_table(pa.Table.from_batches([batch]), source/path.name)
    report["selected_sources"] = [p.name for p in selected]
    manifests = []
    for workers, batch_size in ((1, 31), (3, 47)):
        current = copy.deepcopy(args)
        current.set_config("Database", "file_path", str(source), False)
        cache = out / f"cache-w{workers}"
        for section, key, value in (("Database", "cache_dir", str(cache)), ("Database", "read_batch_size", batch_size),
            ("Database", "cache_chunk_size", 53), ("Parallel", "process_workers", workers),
            ("Parallel", "max_in_flight", 3), ("Parallel", "write_processes", 2), ("Parallel", "max_pending_writes", 2)):
            current.set_config(section, key, value, False)
        CacheBuilder(current).build()
        validation = validate_cache(cache, current, 37)
        manifest = json.loads((cache/"manifest.json").read_text())
        manifests.append(manifest)
        report[f"workers_{workers}"] = dict(validation=validation, seconds=manifest["build_seconds"], storage=manifest["storage"],
                                             audit_counts=manifest["audit_counts"], rejects=manifest["rejection_counts"])
    a, b = cache_rows(out/"cache-w1"), cache_rows(out/"cache-w3")
    assert a == b, "Worker/batch-size changed logical records"
    assert [s["sha256"] for s in manifests[0]["shards"]] == [s["sha256"] for s in manifests[1]["shards"]], "Shard bytes changed"
    report["worker_determinism"] = "logical records and shard bytes identical"
    # Compare all numerical fields of the cached rows with the public inference entry.
    replay = {}
    for path in source.glob("*.parquet"):
        for i, raw in enumerate(pq.read_table(path).to_pylist()):
            raw.update(_source_file=path.name, _source_record_id=i)
            try:
                model = inference_adapter(raw, contract)
            except RejectRecord:
                continue  # Rejections checked through manifest; no fabricated model record.
            replay[model["sample_id"]] = model
    for row in a:
        for key, expected in replay[row["sample_id"]].items():
            equal(row[key], expected)
    report["inference_cache_rows_equal"] = len(a)
    if cli.cases:
        cases = json.loads(Path(cli.cases).read_text())
        processor = Preprocessor(args)
        case_rows, scene_report = [], []
        for i, case in enumerate(cases):
            raw = copy.deepcopy(case["raw"])
            source_row = int(case["metadata"]["source_record_id"])
            processor.data_chunk = pd.DataFrame([raw], index=[source_row])
            row = processor.preprocess().to_dict("records")[0]
            case_rows.append(row)
            scene_report.append(dict(scene=case["scene"], sample_id=row["sample_id"],
                fragment_contexts=row["fragment_n_contexts"], fragment_shape_valid=row["fragment_shape_context_valid"],
                cross_level_valid=row["cross_level_valid"]))
            raw["_source_record_id"] = source_row
            for key, value in inference_adapter(raw, contract).items():
                equal(row[key], value)
        table = pa.Table.from_pylist(case_rows, schema=schema(contract))
        pq.write_table(table, out/"scene-cases.parquet", compression="zstd")
        assert pq.read_table(out/"scene-cases.parquet").to_pylist() == case_rows
        report["scenes"] = scene_report
    # Synthetic legacy-unknown provenance uses an actual raw row; is explicitly labelled as synthetic.
    raw = pq.read_table(source/selected[0].name).slice(0, 1).to_pylist()[0]
    raw.update(_source_file=selected[0].name, _source_record_id=0,
               pre_match_valid=None, frag_match_valid=None, pre_scan_id=None, frag_scan_id=None,
               frag_isolation_lower_mz=None, frag_isolation_upper_mz=None)
    unknown = inference_adapter(raw, contract)
    assert np.asarray(unknown["fragment_acq_count"]).sum() > 0
    assert not np.asarray(unknown["fragment_known_count"]).any()
    assert not unknown["fragment_independent_count_valid"] and not unknown["cross_level_valid"]
    report["synthetic_legacy_unknown"] = "passed"
    started, nbytes = time.perf_counter(), 0
    for _ in range(3):
        for path in (out/"cache-w3").glob("*.parquet"):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=128):
                nbytes += batch.nbytes
    elapsed = time.perf_counter()-started
    report["arrow_read_benchmark"] = dict(rows_per_second=len(a)*3/elapsed, uncompressed_mb_per_second=nbytes/elapsed/1e6,
                                           scope="small warm Arrow read only, not PyTorch/DDP")
    report["columns"] = schema(contract).names
    report["status"] = "passed"
    (out/"verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("status", "schema_files", "schema_rows", "worker_determinism", "inference_cache_rows_equal")}))


if __name__ == "__main__":
    main()
