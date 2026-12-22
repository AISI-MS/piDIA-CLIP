"""Validate v3.3 vocabularies and normalize raw peptide annotations."""
import json
import numbers
from pathlib import Path

import numpy as np
import pandas as pd

from tokenizer import LightTokenizer


ALIASES = {
    "unimod:35": "oxidation", "unimod:4": "carbamidomethyl",
    "unimod:1": "acetyl", "unimod:21": "phosphorylation",
    "unimod:7": "deamidation", "unimod:27": "pyroglu",
    "unimod:28": "pyroglu", "unimod:26": "pyrocarbamidomethyl",
}


def is_entrapment_source(source_name):
    """Classify an input file by its basename, independently of its row label."""
    fields = Path(source_name).name.lower().split(".")
    return {"infopos", "libfilter", "t2d"}.issubset(fields)


def normalize_diann_qvalue(value):
    """Keep source numeric precision; absent or missing values become Parquet null."""
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError("diann_qvalue must be numeric or null")
    value = float(value)
    if np.isnan(value):
        return None
    if not np.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("diann_qvalue must be finite and between 0 and 1, or null")
    return value


def normalize_modifications(value, sequence, tokenizer):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("modification must be a JSON object of zero-based positions to tokens")
    result = {}
    for raw_position, raw_token in value.items():
        if isinstance(raw_position, bool) or not isinstance(raw_position, (str, numbers.Integral)):
            raise ValueError(f"Invalid modification position: {raw_position!r}")
        try:
            position = int(raw_position)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid modification position: {raw_position!r}") from exc
        if not 0 <= position < len(sequence) or position in result:
            raise ValueError(f"Modification position out of range or duplicate: {raw_position!r}")
        token = str(raw_token).strip().lower()
        if token.startswith("(") and token.endswith(")"):
            token = token[1:-1]
        token = ALIASES.get(token, token)
        if token not in tokenizer.token_to_id or token.startswith("["):
            raise ValueError(f"Unknown modification token {raw_token!r} at {position}; update training vocab explicitly")
        if token == "none":
            raise ValueError("Explicit 'none' modification should be omitted from the modification dictionary")
        result[position] = token
    return result


def tokenizers(args):
    return (
        LightTokenizer(vocab_path=args.get_config("Database", "peptide_vocab_path")),
        LightTokenizer(vocab_path=args.get_config("Database", "modification_vocab_path")),
    )


def validate_vocab_contract(args, peptide, modification):
    if modification.token_to_id.get("none") != 0:
        raise ValueError("Modification ID 0 must mean none")
    if len(peptide.id_to_token) > 32:
        raise ValueError("Peptide vocabulary exceeds model embedding size 32")
    if len(modification.id_to_token) > args.get_config("Model", "max_modification", 16):
        raise ValueError("Modification vocabulary exceeds model embedding size")
    if args.get_config("Database", "padding_token", peptide.token_to_id["[PAD]"]) != peptide.token_to_id["[PAD]"]:
        raise ValueError("padding_token does not match training vocabulary")
    training_path = args.get_config("Validation", "training_config_path")
    if training_path:
        from Args import Args
        training = Args(training_path)
        for name in ("peptide_vocab_path", "modification_vocab_path"):
            here = LightTokenizer(vocab_path=args.get_config("Database", name)).id_to_token
            there = LightTokenizer(vocab_path=training.get_config("Database", name)).id_to_token
            if here != there:
                raise ValueError(f"Preprocess vocabulary ID order differs from training: {name}")
        for name in ("rt_dim", "ion_num", "max_charge", "max_modification"):
            if args.get_config("Model", name) != training.get_config("Model", name):
                raise ValueError(f"Preprocess/training Model.{name} differs")
