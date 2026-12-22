# Building the training cache

[build_cache.py](build_cache.py) groups [extracted ion chromatograms](../xic/README.md) by unmodified peptide sequence so that the same sequence stays in one split. By default, about 90% of sequences go to training and 10% to validation.

## Build

Run the following command from the training repository root. The input directory should contain only [XIC Parquet files](../xic/scripts/XIC/SCHEMA.md). Leave their names unchanged so the builder can identify filtered entrapment candidates. The output directory must be new or empty.

```bash
python preprocess/cache-build/build_cache.py \
  --config preprocess/cache-build/configs/cache-build.yaml \
  --input-dir ./xic-train --output-dir ./cache-new
```

The directory flags override the paths in [cache-build.yaml](configs/cache-build.yaml). Command-line paths are relative to your working directory. Paths in the supplied YAML are relative to `preprocess/cache-build/`.

| Setting | Purpose |
|---|---|
| `Database.file_path`, `Database.cache_dir` | Input XIC directory and output cache directory |
| `Database.split_ratio` | Fractions for training, validation and held-out data, in that order |
| `Parallel.process_workers`, `Parallel.write_processes` | Number of workers for preprocessing and writing |
| `Parallel.max_in_flight`, `Parallel.max_staging_gb` | Limits on concurrent tasks and estimated staging space |

## Validate

Use the configuration saved with the cache to check the shards, record counts, peptide assignments and audit files.

```bash
python preprocess/cache-build/build_cache.py \
  --config ./cache-new/resolved_config.yaml --validate-only
```

Look for `"status": "passed"` in the output. The file `validation_report.json` lists accepted and rejected row counts and the reasons for rejection. Before [training](../../README.md), set `Database.cache_dir` in [configs/train.yaml](../../configs/train.yaml) to the validated directory.
