# πDIA-CLIP Training

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.02.09.704949-brightgreen)](https://doi.org/10.64898/2026.02.09.704949)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.18863866-blue)](https://zenodo.org/records/21850269)

## Description

This branch contains the code for training **πDIA-CLIP** on peptide sequences and extracted ion chromatograms (XICs). To analyze samples with the pretrained model, see [inference on the main branch](https://github.com/AISI-MS/piDIA-CLIP/tree/main#usage).

## Installation

Use Bash and Python with a CUDA build of PyTorch. The default precision is `bf16`. If your GPU does not support it, set `Train.precision` to `fp32`. Multi-GPU training uses NCCL.

```bash
git clone --branch train https://github.com/AISI-MS/piDIA-CLIP.git piDIA-CLIP-train
cd piDIA-CLIP-train
python -m pip install -r requirements.txt
```

Install AlphaTims if you work with TIMS data. SwanLab and TensorBoard are optional. Experiment logging is off by default.

## Prepare the training data

Start with the step that matches your data.

| Available data | Next step |
|---|---|
| Raw spectra, DIA-NN reports and spectral libraries | [Extract XICs](preprocess/xic/README.md) and save the Parquet files in `xic-train/`. |
| XIC Parquet files | [Build and validate the training cache](preprocess/cache-build/README.md). |
| A validated cache | Set `Database.cache_dir` in [configs/train.yaml](configs/train.yaml). |

The [preprocessing guide](preprocess/README.md) covers both extraction and cache construction.

## Configuration

Edit [configs/train.yaml](configs/train.yaml) from the repository root. The default configuration reads from `cache-new/` and writes to `outputs/run-01/`. Choose a new output directory for each experiment.

```yaml
Database:
  cache_dir: ./cache-new
  per_device_batch_size: 2048
  num_workers: 8

Train:
  mode: train_eva
  save_model_path: ./outputs/run-01/checkpoints
  save_result_path: ./outputs/run-01/results
```

Batch size and worker count apply to each GPU. Reduce `per_device_batch_size` if you run out of GPU memory. Use `train_eva` to validate after each epoch or `train` to validate once at the end.

## Usage

On a single GPU, select the device and start one process.

```bash
CUDA_VISIBLE_DEVICES=0 NPROC_PER_NODE=1 bash scripts/train_script.sh configs/train.yaml
```

For four GPUs, the [launcher](scripts/train_script.sh) uses devices 0–3 by default.

```bash
bash scripts/train_script.sh configs/train.yaml
```

## Checkpoints

The trainer saves model weights and the full training state in `Train.save_model_path`.

- To resume training, set `Train.resume_path` to the file ending in `_training.pt` and run the same command again.
- To start a new run with existing weights, set `Model.parameter_path` to the file ending in `_model.pt` and leave `Train.resume_path` unset.

## Citation

```bibtex
@article{Liao2026piDIACLIP,
  title   = {πDIA-CLIP: efficient identification of highly heterogeneous proteomics data via a generalized zero-shot framework},
  author  = {Liao, Yucheng and Li, Yongge and Xiao, ZeXu and Miao, ChenChen and Zhao, Xingpu and Zhang, Yuanyuan and Wen, Han and E, Weinan and Chang, Cheng and Zhang, Weijie},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.1101/2026.02.09.704949}
}
```

## Contact

For questions or collaboration inquiries, please contact the corresponding authors:

- Cheng Chang — changcheng@ncpsb.org.cn
- Weijie Zhang — zhangwj@aisi.ac.cn
