from typing import Callable, Dict, Iterable, List, Optional


class LightTokenizer:
    def __init__(
        self,
        vocab_path: Optional[str] = None,
        vocab_tokens: Optional[Iterable[str]] = None,
        cls_token: str = "[CLS]",
        unk_token: str = "[UNK]",
        pad_token: str = "[PAD]",
        sep_token: str = "[SEP]",
        mask_token: str = "[MASK]",
        tokenize_fn: Optional[Callable[[str], List[str]]] = None,
    ):
        self.cls_token = cls_token
        self.unk_token = unk_token
        self.pad_token = pad_token
        self.sep_token = sep_token
        self.mask_token = mask_token
        self._special_tokens = [unk_token, sep_token, pad_token, cls_token, mask_token]

        if vocab_tokens is not None:
            base_tokens = [str(t).strip() for t in vocab_tokens if str(t).strip()]
        elif vocab_path is not None:
            base_tokens = self.load_vocab(vocab_path)
        else:
            base_tokens = []

        seen = set()
        ordered_tokens: List[str] = []
        for token in base_tokens:
            if token not in seen:
                ordered_tokens.append(token)
                seen.add(token)

        for special_token in self._special_tokens:
            if special_token not in seen:
                ordered_tokens.append(special_token)
                seen.add(special_token)

        self.id_to_token: List[str] = ordered_tokens
        self.token_to_id: Dict[str, int] = {token: idx for idx, token in enumerate(self.id_to_token)}
        self.tokenize_fn = tokenize_fn or self._default_tokenize

    @staticmethod
    def load_vocab(vocab_path: str) -> List[str]:
        with open(vocab_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]

    def _default_tokenize(self, text: str) -> List[str]:
        text = text.strip().lower()
        if not text:
            return []
        if " " in text:
            return text.split(" ")
        return [text]

    def convert_tokens_to_ids(self, tokens: List[str]) -> List[int]:
        unk_id = self.token_to_id[self.unk_token]
        return [self.token_to_id.get(token, unk_id) for token in tokens]

    def encode(self, text: str, add_cls: bool = True, add_sep: bool = True) -> List[int]:
        tokens = self.tokenize_fn(text)
        if add_cls:
            tokens = [self.cls_token] + tokens
        if add_sep:
            tokens = tokens + [self.sep_token]
        return self.convert_tokens_to_ids(tokens)
