# πDIA-CLIP: Efficient Identification of Highly Heterogeneous Proteomics Data via a Generalized Zero-Shot Framework

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.02.09.704949-brightgreen)](https://doi.org/10.64898/2026.02.09.704949)
[![Zenodo](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.18863866-blue)](https://zenodo.org/records/21850269)

## Description

**πDIA-CLIP** identifies and quantifies peptide precursors in DIA mass spectrometry data. It uses a pretrained model to score DIA-NN candidates from peptide sequences and extracted ion chromatograms (XICs). You can analyze new samples without retraining the model.

The prefix **π** refers to the [π-HuB project](https://doi.org/10.1038/s41586-024-08249-7).

[Training code](https://github.com/AISI-MS/piDIA-CLIP/tree/train) · [Example data and benchmarks](https://doi.org/10.5281/zenodo.18863866) · [Windows GUI](https://github.com/AISI-MS/piDIA-CLIP/releases) · [Agent guide](https://github.com/AISI-MS/piDIA-CLIP/blob/b25bc6d07f437845b2cfaa96b7967e3045d84df1/README.md#agent-system)

## Installation

Use Linux with Python 3.12. The [requirements file](requirements.txt) specifies a CUDA build of PyTorch. For CPU inference, set `General.use_cuda` to `false` in the configuration file.

```bash
git clone https://github.com/AISI-MS/piDIA-CLIP.git
cd piDIA-CLIP
python -m pip install -r requirements.txt
```

Download DIA-NN and the pretrained weights separately. Keep each `diann-linux` executable with its runtime libraries. Save the weights as `checkpoints/model.pt` or set `Infer.checkpoint` to the file's location.

## Configuration

Choose the template for your DIA-NN installation. Set `Search.diann_path` to the executable or the directory that contains it.

| DIA-NN | Standard configuration | Detailed configuration |
|---|---|---|
| 2.0 | [infer-diann2.0.yaml](config/infer-diann2.0.yaml) | [infer-diann2.0-detailed.yaml](config/infer-diann2.0-detailed.yaml) |
| 2.3.2 | [infer-diann2.3.2.yaml](config/infer-diann2.3.2.yaml) | [infer-diann2.3.2-detailed.yaml](config/infer-diann2.3.2-detailed.yaml) |
| 2.7 | [infer-diann2.7.yaml](config/infer-diann2.7.yaml) | [infer-diann2.7-detailed.yaml](config/infer-diann2.7-detailed.yaml) |

The 2.7 template uses DIA-NN 2.7 for targets and 2.3.2 for decoys. List both paths in `Search.diann_path`, with 2.3.2 first.

For a single run with a spectral library, edit the following fields in `config/infer-diann2.3.2.yaml`. Paths in the file are relative to `config/`. Command-line paths are relative to your working directory.

```yaml
General:
  output_dir: ../results/sample

Input:
  mzml: [/data/sample.mzML]
  library: /data/humanlib.parquet

Search:
  diann_path: /opt/diann-2.3.2/diann-linux
```

To search from a FASTA file, leave `Input.library` empty and set `Input.fasta`. To reuse a DIA-NN search, leave both fields empty and set `Input.report` to a list of pairs. Each pair contains the report and its matching output library with decoys. Keep the search log and original target library available.

## Usage

Run the command from the repository root. Add `--dry-run` to check the inputs before starting the analysis.

```bash
python scripts/pidia.py --config config/infer-diann2.3.2.yaml
```

### Match between runs

For multiple runs that share a library, pass all mzML files to `--mzml` and add `--mbr`. This example uses the 2.7 template. Set both DIA-NN paths in that file first.

```bash
python scripts/pidia.py \
  --config config/infer-diann2.7-detailed.yaml \
  --mzml /data/ms/BreastSpatial/M244.mzML \
         /data/ms/BreastSpatial/M245.mzML \
         /data/ms/BreastSpatial/M246.mzML \
         /data/ms/BreastSpatial/M247.mzML \
  --library /data/lib/humanlib.parquet \
  --out results/spatial_example \
  --mbr
```

## Output

Each run produces three files in the output directory. For `sample.mzML`, `sample.diaclip.all.parquet` contains all scored candidates. The filtered results are available as `sample.diaclip.fdr.parquet` and `sample.diaclip.fdr.tsv`.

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
