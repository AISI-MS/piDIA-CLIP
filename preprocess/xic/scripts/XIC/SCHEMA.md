# XIC Parquet schema

Each row represents one precursor candidate from a single run. The [extractor](../../README.md) writes the following fields through [ParquetWriter.py](ParquetWriter.py).

| Group | Columns | Description |
|---|---|---|
| Candidate | `label`, `peptide`, `charge`, `modification`, `diann_qvalue` | Training label, peptide sequence, precursor charge, serialized modifications, and DIA-NN q-value |
| Source | `project_id`, `file_id`, `source_decoy`, `library_source_path`, `report_source_path`, `source_report_row_index` | Project, raw file, original decoy flag, and source records |
| Precursor traces | `pre_mz`, `pre_RT`, `pre_chrom`, `pre_ppm`, `pre_observed_mz`, `pre_match_valid` | MS1 ion and time axes, intensities, signed mass errors, observed m/z values, and peak matches |
| Fragment traces | `frag_mz`, `frag_RT`, `frag_chrom`, `frag_ppm`, `frag_observed_mz`, `frag_match_valid` | Corresponding MS2 axes and measurements |
| Extraction | `extraction_ppm_tolerance`, `ms1_pairing`, `pre_scan_id`, `frag_scan_id`, `ms1_pair_valid`, `ms1_ms2_delta_rt_sec` | Configured tolerance, scan identities, and MS1–MS2 pairing |
| Isolation windows | `frag_isolation_lower_mz`, `frag_isolation_upper_mz` | Lower and upper m/z bounds of each selected MS2 scan |
| Retention time | `rt_start`, `rt_end`, `rt_observed_min`, `rt_predicted_min`, `rt_delta_min` | DIA-NN window boundaries, observed and predicted retention times, and their signed difference in minutes |
| Fragment annotations | `frag_type`, `frag_charge`, `frag_series_number`, `frag_loss_type`, `frag_exclude_from_quant`, `frag_library_row_index`, `frag_lib_rel_intensity` | Transition annotations, quantification exclusion flag, original library row, and relative intensity |

## Peak measurements

Each matrix stores ions by row and scans by column. The precursor axes are `pre_mz` and `pre_RT`. The fragment axes are `frag_mz` and `frag_RT`.

For mzML data, use `pre_match_valid` or `frag_match_valid` to identify matched peaks. A zero mass error can mean either an exact match or a missing peak. If an MS1 match is missing, `ms1_pair_valid` indicates whether a preceding MS1 scan was available.

The signed mass error in ppm is `(observed m/z - target m/z) / target m/z × 1,000,000`. Negative values indicate peaks below the target m/z.

## Retention times

| Field | Unit | Definition |
|---|---|---|
| `rt_start`, `rt_end` | Minutes | Original DIA-NN `RT.Start` and `RT.Stop`, even when jitter changes the extraction window |
| `rt_observed_min`, `rt_predicted_min` | Minutes | DIA-NN `RT` and `Predicted.RT` |
| `rt_delta_min` | Minutes | `rt_observed_min - rt_predicted_min` |
| `pre_RT`, `frag_RT` | Seconds | Trace times for the selected MS1 and MS2 scans |
| `ms1_ms2_delta_rt_sec` | Seconds | `frag_RT` minus paired `pre_RT` |

With `ms1_pairing: previous`, the extractor uses the latest preceding MS1 scan, which can fall before the extraction window.

## Source records

Use `project_id` and `file_id` together to identify a raw file. Set `Input.project_id` explicitly if directory names do not uniquely identify your projects. The file ID includes the `.mzML` or `.d` extension.

Fragment annotations follow `frag_mz` in library order, including duplicate transitions. Use `library_source_path` and the zero-based `frag_library_row_index` to locate the original library row. When several report rows contribute to a single record, `source_report_row_index` can be null. The `source_decoy` field preserves the original library assignment even if later filtering changes the training label.

## TIMS data

The `.d` reader aggregates peaks across frames and mobility windows. Observed m/z, match flags and per-scan isolation bounds are null for these aggregates. The signed errors can cancel during averaging.
