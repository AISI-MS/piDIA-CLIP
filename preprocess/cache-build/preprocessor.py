"""Tokenize XIC rows and attach annotations to the shared raw-support features."""
import pandas as pd

import xicv8_info
from intensity_info import intensity_record
from raw_support import RejectRecord, contract_from_args, process_raw_record
from raw_support_schema import typed_record, schema
from rt_metadata import normalize_rt_scalar
from validation import (
    is_entrapment_source, normalize_diann_qvalue, normalize_modifications,
    tokenizers, validate_vocab_contract,
)


class Preprocessor:
    def __init__(self, args, data_chunk=None):
        self.args = args
        self.data_chunk = data_chunk
        self.peptide_tokenizer, self.modification_tokenizer = tokenizers(args)
        validate_vocab_contract(args, self.peptide_tokenizer, self.modification_tokenizer)
        self.audit = []

    def _preprocess_peptide(self, sequence: str, modification: dict):
        tokens = list(sequence.lower())
        unknown = sorted(set(tokens) - self.peptide_tokenizer.token_to_id.keys())
        if unknown:
            raise ValueError(f"Unknown peptide tokens: {unknown}")
        peptide_ids = self.peptide_tokenizer.convert_tokens_to_ids(["[CLS]"] + tokens + ["[SEP]"])
        modification_ids = [0] * len(peptide_ids)
        for key, token in modification.items():
            modification_ids[key + 1] = self.modification_tokenizer.token_to_id[token]
        return peptide_ids, modification_ids

    def _format_modified_sequence(self, sequence: str, modifications: dict[int, str]) -> str:
        result = ""
        for index, amino_acid in enumerate(sequence):
            result += amino_acid
            if index in modifications:
                result += f"({modifications[index]})"
        return result

    def preprocess(self):
        contract = contract_from_args(self.args)
        wanted = schema(contract)
        rows = []
        self.audit = []
        for index, series in self.data_chunk.iterrows():
            raw = series.to_dict()
            raw["_source_record_id"] = int(index)
            try:
                row, audit = process_raw_record(raw, contract)
                modifications = normalize_modifications(raw["modification"], raw["peptide"], self.modification_tokenizer)
                ids, mods = self._preprocess_peptide(raw["peptide"], modifications)
                row.update(xicv8_info.record(raw, 12))
                row.update(intensity_record(raw["frag_mz"], raw["frag_lib_rel_intensity"], 12, compact=True))
                row["rt_delta_min"] = normalize_rt_scalar(raw.get("rt_delta_min"), "rt_delta_min")
                row.update(peptide_ids=ids, modification_ids=mods, charge=int(raw["charge"]), label=1 if int(raw["label"]) == 1 else 0,
                           modified_peptide=self._format_modified_sequence(raw["peptide"], modifications),
                           is_entrapment=is_entrapment_source(raw["_source_file"]), diann_qvalue=normalize_diann_qvalue(raw.get("diann_qvalue")))
                if not 0 <= row["charge"] < self.args.get_config("Model", "max_charge", 10):
                    raise ValueError("Precursor charge outside vocabulary")
                row = typed_record(row, contract, wanted)
                xicv8_info.validate_record(row, self.args)
                rows.append(row)
                self.audit.append(audit)
            except RejectRecord as exc:
                self.audit.append(dict(status="rejected", reason=exc.reason, detail=str(exc)[:500],
                                            source_file=raw["_source_file"], source_record_id=int(index)))
        return pd.DataFrame(rows)
