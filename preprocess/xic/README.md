# Extracting ion chromatograms

The extractor writes target and decoy chromatograms to separate [Parquet files](scripts/XIC/SCHEMA.md). Run commands from the training repository root. If you have already copied the [templates](configs/) into `run-configs/`, skip this step.

```bash
mkdir -p run-configs
cp -n preprocess/xic/configs/*.yaml run-configs/
```

## Input files

Use one directory per run. For example, if the raw file is `/data/project/A/A.mzML` and the DIA-NN results are in `/data/project/A/diann/`, edit the `Input` section of `run-configs/pos.yaml` as follows.

```yaml
Input:
  dirs:
    - /data/project/A
  work_dir: diann
  library: target_lib.parquet
  report: target_report.parquet
```

Use the same directories in `run-configs/infoneg.yaml`. Set `library` and `report` to the files containing decoys, such as `all_lib.parquet` and `all_report.parquet`. Each report must cover a single run.

Relative paths in `Input.dirs` and `General.output_dir` start at the YAML file's directory. `Input.work_dir` starts at each run directory. The library and report paths start at the DIA-NN working directory.

For [TIMS data](scripts/XIC/SCHEMA.md#tims-data), install AlphaTims, use one `.d` directory per run and provide the DIA-NN log and ion mobility windows. Set `Input.is_tims: true` and `Extraction.ms1_pairing: none`.

## Extract targets and decoys

```bash
python preprocess/xic/scripts/xic_script.py \
  --configs run-configs/pos.yaml run-configs/infoneg.yaml \
  --output-dir ./xic-train
```

Add `--dry-run` to check the input paths and output filenames. The extractor stops if an output file already exists. Keep the generated filenames when [building the cache](../cache-build/README.md).

## Optional entrapment negatives

Set `run-configs/infopos.yaml` to read the entrapment search results. Keep its output in `xic-entrapment/` because these candidates still carry positive labels. Leave the output suffix unchanged so the filter can find the files.

In `run-configs/filter_entrapment.yaml`, add one entry under `Datasets` per sample group. Set `name`, `input_dir`, `output_dir` and `libraries`. Choose reference libraries for the species present in the samples. Relative paths start at the filter configuration file's directory.

```bash
python preprocess/xic/scripts/xic_script.py --config run-configs/infopos.yaml
python preprocess/xic/scripts/filter_entrapment.py --config run-configs/filter_entrapment.yaml
```

The second command previews the files. Check that filtered candidates will go to `xic-train/`, then run the filter.

```bash
python preprocess/xic/scripts/filter_entrapment.py \
  --config run-configs/filter_entrapment.yaml --execute
```

The filter compares each peptide against target sequences in the reference libraries, treating isoleucine and leucine as equivalent. It writes only candidates absent from the reference set, assigns them label `0` and saves a CSV summary.
