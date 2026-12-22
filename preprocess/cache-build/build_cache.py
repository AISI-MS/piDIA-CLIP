#!/usr/bin/env python3
import argparse
import logging
import json
from pathlib import Path
from Args import Args
from cache_builder import CacheBuilder
from raw_support_cache import validate_cache

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(process)d - %(levelname)s - %(message)s")
    parser = argparse.ArgumentParser(description="Build or validate a Parquet cache for training.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-rows", type=int, help="Bounded smoke build into a separate output directory")
    parser.add_argument("--input-dir", help="Directory containing only training XIC Parquet files")
    parser.add_argument("--output-dir")
    parser.add_argument("--validate-only", action="store_true")
    cli = parser.parse_args()
    args = Args(cli.config)
    if cli.input_dir:
        if cli.validate_only:
            parser.error("--input-dir is only used when building a cache")
        args.set_config("Database", "file_path", str(Path(cli.input_dir).resolve()), is_save=False)
    if cli.output_dir:
        args.set_config("Database", "cache_dir", str(Path(cli.output_dir).resolve()), is_save=False)
    if cli.max_rows is not None and (cli.max_rows <= 0 or not cli.output_dir):
        parser.error("--max-rows requires a positive limit and --output-dir")
    if cli.validate_only:
        report = validate_cache(args.get_config("Database", "cache_dir"), args,
                                args.get_config("Validation", "batch_size", 4096))
        print(json.dumps({"status": report["status"], "rows": report["rows"], "files": len(report["files"])}))
    else:
        files = CacheBuilder(args, max_rows=cli.max_rows).build()
        print(json.dumps({k: len(v) for k, v in files.items()}))

if __name__ == "__main__":
    main()
