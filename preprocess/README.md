# Preparing training data

Run these commands from the root of the training repository. If you already have [XIC files](xic/scripts/XIC/SCHEMA.md), start with the cache. If you have a validated cache, go straight to [training](../README.md).

## Extract chromatograms

For each run, prepare the mzML file, its DIA-NN report and the corresponding spectral library. Copy the [extraction templates](xic/configs/) into a working directory.

```bash
mkdir -p run-configs
cp -n preprocess/xic/configs/*.yaml run-configs/
```

Edit `run-configs/pos.yaml` and `run-configs/infoneg.yaml` to use the same runs. The first selects targets and the second selects decoys. See the [input example](xic/README.md#input-files) for the expected directory layout.

```bash
python preprocess/xic/scripts/xic_script.py \
  --configs run-configs/pos.yaml run-configs/infoneg.yaml \
  --output-dir ./xic-train
```

Add `--dry-run` to check paths before extraction. If you use [entrapment negatives](xic/README.md#optional-entrapment-negatives), filter them before adding them to `xic-train/`.

## Build and validate the cache

The [cache builder](cache-build/README.md) reads every Parquet file directly inside `xic-train/`. Keep reports, libraries and other Parquet files elsewhere. Use an empty or new directory for the cache.

```bash
python preprocess/cache-build/build_cache.py \
  --config preprocess/cache-build/configs/cache-build.yaml \
  --input-dir ./xic-train --output-dir ./cache-new

python preprocess/cache-build/build_cache.py \
  --config ./cache-new/resolved_config.yaml --validate-only
```

Once validation passes, check that `Database.cache_dir` in [configs/train.yaml](../configs/train.yaml) points to the cache. The default is `./cache-new`.
