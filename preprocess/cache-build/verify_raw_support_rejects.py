"""Exercise audit accounting through the actual multiprocessing cache writer."""
import argparse
import copy
import json
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from Args import Args
from cache_builder import CacheBuilder
from raw_support_cache import validate_cache


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    cli = parser.parse_args()
    args = Args(cli.config)
    root = Path(cli.output)
    root.mkdir(exist_ok=False)
    source = root/"raw"
    source.mkdir()
    pf = pq.ParquetFile(cli.source)
    original = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
    cases = [copy.deepcopy(original) for _ in range(4)]
    cases[0]["frag_ppm"][0][0] = float("nan")
    cases[0]["frag_match_valid"][0][0] = True
    cases[1]["pre_RT"] = [None]*len(cases[1]["pre_RT"])
    cases[1]["frag_RT"] = [None]*len(cases[1]["frag_RT"])
    cases[2]["frag_chrom"][0][0] = -1.
    for key in ("pre_RT", "pre_chrom", "pre_ppm", "pre_match_valid", "pre_scan_id", "ms1_pair_valid"):
        cases[3][key] = None
    pq.write_table(pa.Table.from_pylist(cases, schema=pf.schema_arrow), source/"adversarial.pos.rtinfo.intinfo.v8.parquet")
    for section, key, value in (("Database", "file_path", str(source)), ("Database", "cache_dir", str(root/"cache")),
        ("Database", "read_batch_size", 2), ("Database", "cache_chunk_size", 1),
        ("Parallel", "process_workers", 2), ("Parallel", "max_in_flight", 2)):
        args.set_config(section, key, value, False)
    CacheBuilder(args).build()
    report = validate_cache(root/"cache", args)
    manifest = json.loads((root/"cache/manifest.json").read_text())
    assert manifest["accepted_rows"] == 2 and manifest["rejected_rows"] == 2
    assert manifest["rejection_counts"] == {"no_usable_time": 1, "invalid_intensity": 1}
    report["rejection_counts"] = manifest["rejection_counts"]
    (root/"verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
