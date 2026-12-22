"""Build compact model inputs and per-record audit entries."""
import pandas as pd
from .raw_support import RejectRecord, contract_from_args, process_raw_record
from .raw_support_schema import typed_record, schema
from .rt_metadata import normalize_rt_info
from .intensity_info import intensity_record
from .validation import normalize_modifications, normalize_diann_qvalue, is_entrapment_source
from . import xicv8_info


def preprocess(processor):
    contract = contract_from_args(processor.args)
    wanted = schema(contract)
    rows = []
    processor.audit = []
    for index, series in processor.data_chunk.iterrows():
        raw = series.to_dict()
        raw["_source_record_id"] = int(index)
        try:
            row, audit = process_raw_record(raw, contract)
            modifications = normalize_modifications(raw["modification"], raw["peptide"], processor.modification_tokenizer)
            ids, mods = processor._preprocess_peptide(raw["peptide"], modifications)
            annotations, _ = xicv8_info.record(raw, 12, annotations_only=True, compact=True)
            row.update(annotations)
            row.update(intensity_record(raw["frag_mz"], raw["frag_lib_rel_intensity"], 12))
            # Validate the entire inference RT window before keeping only the model input.
            row["rt_delta_min"] = normalize_rt_info(raw)["rt_delta_min"]
            row.update(peptide_ids=ids, modification_ids=mods, charge=int(raw["charge"]), label=1 if int(raw["label"]) == 1 else 0,
                       modified_peptide=processor._format_modified_sequence(raw["peptide"], modifications),
                       is_entrapment=is_entrapment_source(raw["_source_file"]), diann_qvalue=normalize_diann_qvalue(raw.get("diann_qvalue")))
            if not 0 <= row["charge"] < processor.args.get_config("Model", "max_charge", 10):
                raise ValueError("Precursor charge outside vocabulary")
            row = typed_record(row, contract, wanted)
            xicv8_info.validate_record(row, processor.args)
            rows.append(row)
            processor.audit.append(audit)
        except RejectRecord as exc:
            processor.audit.append(dict(status="rejected", reason=exc.reason, detail=str(exc)[:500],
                                        source_file=raw["_source_file"], source_record_id=int(index)))
    return pd.DataFrame(rows)
