"""Keep the training vocabulary order, including missing special tokens."""
from pathlib import Path


class LightTokenizer:
    def __init__(self, vocab_path):
        tokens = Path(vocab_path).read_text(encoding="utf-8").splitlines()
        ordered = dict.fromkeys(t.strip() for t in tokens if t.strip())
        for token in ("[UNK]", "[SEP]", "[PAD]", "[CLS]", "[MASK]"):
            ordered.setdefault(token)
        self.id_to_token = list(ordered)
        self.token_to_id = {token: idx for idx, token in enumerate(ordered)}

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        unk_id = self.token_to_id["[UNK]"]
        return [self.token_to_id.get(token, unk_id) for token in tokens]
