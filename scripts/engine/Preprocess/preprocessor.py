"""Tokenization and compact raw-support preprocessing for v3.3 inference."""
import pandas as pd

from . import raw_support_adapter
from .tokenizer import LightTokenizer
from .validation import validate_vocab_contract


class Preprocessor:
    def __init__(self, args, data_chunk: pd.DataFrame | None = None):
        self.args = args
        self.peptide_tokenizer = LightTokenizer(args.get_config("Database", "peptide_vocab_path"))
        self.modification_tokenizer = LightTokenizer(args.get_config("Database", "modification_vocab_path"))
        validate_vocab_contract(args, self.peptide_tokenizer, self.modification_tokenizer)
        self.data_chunk = data_chunk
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
        return raw_support_adapter.preprocess(self)
