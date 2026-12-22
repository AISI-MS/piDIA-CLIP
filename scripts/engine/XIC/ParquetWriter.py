from .RTInfo import RT_FIELDS
from .LibraryMetadata import FRAGMENT_FIELDS, SOURCE_FIELDS
import json
import os
import tempfile
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd
vector = pa.list_(pa.field("element", pa.float64()))
matrix = pa.list_(pa.field("element", vector))
bool_matrix = pa.list_(pa.list_(pa.bool_()))
SCHEMA = pa.schema([
 ("label", pa.int64()), ("peptide", pa.string()),
 ("charge", pa.int64()), ("modification", pa.string()),
 ("pre_chrom", matrix), ("pre_ppm", matrix),
 ("pre_RT", vector), ("pre_mz", vector),
 ("frag_chrom", matrix), ("frag_ppm", matrix),
 ("frag_RT", vector), ("frag_mz", vector),
 ("pre_observed_mz", matrix), ("frag_observed_mz", matrix),
 ("pre_match_valid", bool_matrix), ("frag_match_valid", bool_matrix),
 ("extraction_ppm_tolerance", pa.float64()),
 ("project_id", pa.string()), ("file_id", pa.string()),
 ("frag_isolation_lower_mz", vector), ("frag_isolation_upper_mz", vector),
 ("frag_type", pa.list_(pa.string())),
 ("frag_charge", pa.list_(pa.int64())),
 ("frag_series_number", pa.list_(pa.int64())),
 ("frag_loss_type", pa.list_(pa.string())),
 ("frag_exclude_from_quant", pa.list_(pa.int64())),
 ("frag_library_row_index", pa.list_(pa.int64())),
 ("source_decoy", pa.int64()),
 ("library_source_path", pa.string()), ("report_source_path", pa.string()),
 ("source_report_row_index", pa.int64()),
 ("diann_qvalue", pa.float64()),
 ("ms1_pairing", pa.string()),
 ("pre_scan_id", pa.list_(pa.field("element", pa.int64()))), ("frag_scan_id", pa.list_(pa.field("element", pa.int64()))),
 ("ms1_pair_valid", pa.list_(pa.field("element", pa.bool_()))),
 ("ms1_ms2_delta_rt_sec", vector),
 ("rt_start", pa.float64()), ("rt_end", pa.float64()),
] + [pa.field(name, pa.float64()) for name in RT_FIELDS] + [
 ("frag_lib_rel_intensity", pa.list_(pa.field("element", pa.float32()))),
], metadata={
 b'xic_schema_version': b'8.1',
 b'ppm_definition': b'signed (observed_mz - target_mz) / target_mz * 1e6, using existing extractor numerical precision; peak selection still minimizes absolute ppm',
 b'ppm_missing_value': b'0.0 on unmatched peaks or invalid MS1 pairs; use match_valid, never ppm==0, to determine a hit',
 b'project_id_definition': b'explicit config project_id or nearest PXD/MSV ancestor; private projects use inferred project directory name',
 b'file_id_definition': b'raw input basename including extension; combine with project_id for cross-project identity',
 b'observed_mz_definition': b'same selected peak as chrom; null on no match; read directly from selected peak',
 b'observed_mz_precision': b'mzML shared peak buffer float32, serialized as float64; no raw float64 precision recovery',
 b'match_valid_definition': b'mzML: selected peak strictly within extraction_ppm_tolerance; zero intensity may be valid; invalid MS1 pair is false',
 b'observation_axes': b'pre fields: [pre_mz][pre_RT]; frag fields: [frag_mz][frag_RT]',
 b'frag_isolation_axis': b'frag_RT / frag_scan_id, one actual selected MS2 window per time point; not demultiplexed',
 b'fragment_annotation_axis': b'frag_mz; preserve original transition order and duplicates; missing annotation is null',
 b'library_row_identity': b'library_source_path + frag_library_row_index (zero-based physical row before joins); source_decoy retained',
 b'legacy_tims_aggregate': b'observed_mz/match_valid/isolation unavailable (null), since legacy intensities combine mobility peaks/frames',
 b'ms1_pairing_definition': b'previous: latest preceding MS1, no interpolation; invalid pairs have null observations and zero ppm',
 b'ms1_ms2_delta_rt_definition': b'frag_RT - paired pre_RT, seconds',
 b'frag_lib_rel_intensity_source': b'DIA-NN library Relative.Intensity',
 b'frag_lib_rel_intensity_axis': b'frag_mz',
 b'rt_scalar_unit': b'minute',
 b'rt_observed_source': b'DIA-NN report RT',
 b'rt_predicted_source': b'DIA-NN report Predicted.RT',
 b'rt_delta_definition': b'rt_observed_min - rt_predicted_min',
 b'rt_trace_unit': b'second',
 b'rt_window_source': b'original DIA-NN RT.Start / RT.Stop, in minutes',
})

def flatten(record):
 pre, frag = record["pre"], record["frag"]
 row = {"label": int(record["label"]), "peptide": pre["peptide"], "charge": int(pre["charge"]), "modification": json.dumps(pre["modification"], ensure_ascii=False)}
 for name, part in (("pre", pre), ("frag", frag)):
  for field in ("chrom", "ppm", "RT", "mz"):
   row[name + "_" + field] = part[field]
  for field in ('observed_mz', 'match_valid'):
   row[name + '_' + field] = part.get(field)
 row['ms1_pairing'] = record.get('ms1_pairing', 'none')
 for name in ('pre_scan_id', 'frag_scan_id', 'ms1_pair_valid', 'ms1_ms2_delta_rt_sec'):
  row[name] = record.get(name)
 for name in ('project_id', 'file_id', 'frag_isolation_lower_mz', 'frag_isolation_upper_mz'):
  row[name] = record.get(name)
 for name in FRAGMENT_FIELDS:
  values = record.get(name)
  convert = str if name in ('frag_type', 'frag_loss_type') else int
  row[name] = None if values is None else [
   None if pd.isna(value) else convert(value) for value in values]
 for name in SOURCE_FIELDS:
  value = record.get(name)
  row[name] = None if pd.isna(value) else (
   int(value) if name in ('source_decoy', 'source_report_row_index') else str(value))
 for name in ['diann_qvalue', 'extraction_ppm_tolerance'] + RT_FIELDS:
  value = record.get(name)
  row[name] = None if value is None or value != value else float(value)
 for dest, source in [('rt_start', 'rt_start_original'), ('rt_end', 'rt_stop_original')]:
  value = record.get(source)
  row[dest] = None if value is None or value != value else float(value)
 intensities = frag.get("lib_rel_intensity")
 row["frag_lib_rel_intensity"] = None if intensities is None else [
  None if value is None or value != value else float(value) for value in intensities]
 return row

def write_parquet(records, path, batch_size=1024):
 """Atomic ZSTD output; preserve record order and variable-length traces."""
 directory = os.path.dirname(os.path.abspath(path))
 fd, temporary = tempfile.mkstemp(prefix=".xic-", suffix=".partial", dir=directory)
 os.close(fd)
 try:
  with pq.ParquetWriter(temporary, SCHEMA, compression="zstd") as writer:
   batch = []
   for record in records:
    batch.append(flatten(record))
    if len(batch) >= batch_size:
     writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
     batch.clear()
   if batch:
    writer.write_table(pa.Table.from_pylist(batch, schema=SCHEMA))
  os.replace(temporary, path)
 finally:
  if os.path.exists(temporary):
   os.unlink(temporary)
