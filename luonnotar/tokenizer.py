"""Muse Glimmer 1.5 tokenizer implemented from the published tokenizer specification.

Vocabulary, added tokens, merges, BOS/EOS ids and the chat template come from GGUF
metadata. The pre-tokenization regex and byte-level BPE rules match the official
tokenizer.json. No inference-engine tokenizer code is used.
"""

from __future__ import annotations

import codecs
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as _regex

from .gguf_meta import read_gguf_metadata


# Copied as data from tokenizer.json -> pre_tokenizer.pretokenizers[0].pattern.Regex
O200K_LIKE_PRETOKEN_RE = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    r"|\p{N}{1,3}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    """The standard reversible byte <-> printable-Unicode table used by GPT-2 BPE."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_ENCODER = _gpt2_bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


class TokenizerError(RuntimeError):
    pass


@dataclass(frozen=True)
class TokenizerConfig:
    model: str
    pre: str
    bos_id: int
    eos_id: int
    eom_id: int | None
    eot_id: int | None
    pad_id: int | None
    add_bos_token: bool
    vocab_size: int
    base_vocab_size: int
    chat_template: str


class MuseTokenizer:
    """Byte-level BPE tokenizer for the Muse Glimmer 1.5 GGUF vocabulary."""

    def __init__(
        self,
        tokens: Sequence[str],
        token_types: Sequence[int] | None,
        merges: Sequence[str | Sequence[str]],
        *,
        bos_id: int,
        eos_id: int,
        eom_id: int | None = None,
        eot_id: int | None = None,
        pad_id: int | None = None,
        add_bos_token: bool = True,
        chat_template: str = "",
        pre: str = "inkling2",
        model: str = "gpt2",
    ) -> None:
        if model != "gpt2":
            raise TokenizerError(f"unsupported tokenizer model {model!r}; expected 'gpt2'")
        if pre != "inkling2":
            raise TokenizerError(f"unsupported tokenizer pre-type {pre!r}; expected 'inkling2'")
        self._tokens = list(tokens)
        self._token_to_id: dict[str, int] = {}
        for i, tok in enumerate(self._tokens):
            if tok in self._token_to_id:
                raise TokenizerError(f"duplicate token in vocabulary: {tok!r}")
            self._token_to_id[tok] = i
        self._token_types = list(token_types) if token_types is not None else None

        if not (0 <= bos_id < len(self._tokens)):
            raise TokenizerError(f"BOS id {bos_id} outside vocabulary")
        if not (0 <= eos_id < len(self._tokens)):
            raise TokenizerError(f"EOS id {eos_id} outside vocabulary")
        # In the official tokenizer, ids [0, 200000) are base BPE entries and
        # [200000, 202048) are added special tokens. The first special token is BOS.
        self._base_vocab_size = 200000 if len(self._tokens) == 202048 else bos_id
        if not (0 <= self._base_vocab_size <= len(self._tokens)):
            raise TokenizerError("invalid base vocabulary size")
        if self._base_vocab_size < len(self._tokens):
            if self._tokens[self._base_vocab_size] != "<|begin_of_text|>":
                raise TokenizerError(
                    "unexpected special-token boundary: "
                    f"token[{self._base_vocab_size}]={self._tokens[self._base_vocab_size]!r}"
                )
        self._special_start = self._base_vocab_size
        self._special_ids = set(range(self._special_start, len(self._tokens)))
        self._special_tokens = [
            (i, self._tokens[i]) for i in range(self._special_start, len(self._tokens))
        ]

        pairs: dict[tuple[str, str], int] = {}
        for i, merge in enumerate(merges):
            if isinstance(merge, str):
                parts = merge.split(" ")
                if len(parts) != 2:
                    raise TokenizerError(f"malformed merge entry #{i}: {merge!r}")
                a, b = parts
            else:
                if len(merge) != 2:
                    raise TokenizerError(f"malformed merge entry #{i}: {merge!r}")
                a, b = merge
            if (a, b) in pairs:
                raise TokenizerError(f"duplicate merge entry #{i}: {(a, b)!r}")
            pairs[(a, b)] = i
        self._merge_ranks = pairs
        self._merge_count = len(pairs)

        self._pretoken_re = _regex.compile(O200K_LIKE_PRETOKEN_RE)
        # Longest-first alternation reproduces AddedVocabulary trie matching for the
        # literal special token strings.
        sorted_specials = sorted(self._special_tokens, key=lambda it: (-len(it[1]), it[0]))
        special_pattern = "|".join(_regex.escape(tok) for _, tok in sorted_specials)
        self._special_re = _regex.compile(special_pattern) if special_pattern else None
        self._special_id_by_text = {tok: i for i, tok in self._special_tokens}
        self._piece_cache: dict[str, tuple[int, ...]] = {}

        self.config = TokenizerConfig(
            model=model,
            pre=pre,
            bos_id=bos_id,
            eos_id=eos_id,
            eom_id=eom_id,
            eot_id=eot_id,
            pad_id=pad_id,
            add_bos_token=bool(add_bos_token),
            vocab_size=len(self._tokens),
            base_vocab_size=self._base_vocab_size,
            chat_template=chat_template,
        )

    @classmethod
    def from_gguf(cls, path: str | Path) -> "MuseTokenizer":
        meta = read_gguf_metadata(path)
        f = meta["fields"]

        def need(key: str) -> Any:
            if key not in f:
                raise TokenizerError(f"GGUF metadata is missing {key}")
            return f[key]

        tokens = need("tokenizer.ggml.tokens")
        merges = need("tokenizer.ggml.merges")
        bos_id = int(need("tokenizer.ggml.bos_token_id"))
        eos_id = int(need("tokenizer.ggml.eos_token_id"))
        token_index = {tok: i for i, tok in enumerate(tokens)}

        def special_from_metadata(key: str, token_text: str) -> int | None:
            if key in f:
                return int(f[key])
            value = token_index.get(token_text)
            if value is not None and value >= 200000:
                return value
            return None

        return cls(
            tokens,
            f.get("tokenizer.ggml.token_type"),
            merges,
            bos_id=bos_id,
            eos_id=eos_id,
            eom_id=special_from_metadata("tokenizer.ggml.eom_token_id", "<|eom|>"),
            eot_id=special_from_metadata("tokenizer.ggml.eot_token_id", "<|eot|>"),
            pad_id=(
                int(f["tokenizer.ggml.padding_token_id"])
                if "tokenizer.ggml.padding_token_id" in f
                else None
            ),
            add_bos_token=bool(f.get("tokenizer.ggml.add_bos_token", True)),
            chat_template=str(f.get("tokenizer.chat_template", "")),
            pre=str(need("tokenizer.ggml.pre")),
            model=str(need("tokenizer.ggml.model")),
        )

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    @property
    def bos_id(self) -> int:
        return self.config.bos_id

    @property
    def eos_id(self) -> int:
        return self.config.eos_id

    @property
    def bos_token(self) -> str:
        return self._tokens[self.config.bos_id]

    def token_text(self, token_id: int) -> str:
        return self._tokens[token_id]

    def token_ids(self) -> list[str]:
        return self._tokens

    def is_special(self, token_id: int) -> bool:
        return token_id in self._special_ids

    def token_bytes(self, token_id: int) -> bytes:
        tok = self._tokens[token_id]
        if token_id in self._special_ids:
            return tok.encode("utf-8")
        try:
            return bytes(BYTE_DECODER[ch] for ch in tok)
        except KeyError as exc:
            raise TokenizerError(f"token id {token_id} is not valid byte-level BPE: {tok!r}") from exc

    def _bpe_piece(self, piece: str) -> tuple[int, ...]:
        cached = self._piece_cache.get(piece)
        if cached is not None:
            return cached
        symbols = [BYTE_ENCODER[b] for b in piece.encode("utf-8")]
        if not symbols:
            return ()
        if len(symbols) == 1:
            result = (self._token_to_id[symbols[0]],)
            self._piece_cache[piece] = result
            return result

        ranks = self._merge_ranks
        while len(symbols) > 1:
            best_rank = None
            best_pair = None
            for a, b in zip(symbols, symbols[1:]):
                r = ranks.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            n = len(symbols)
            while i < n:
                if i + 1 < n and symbols[i] == a and symbols[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged

        try:
            result = tuple(self._token_to_id[s] for s in symbols)
        except KeyError as exc:
            raise TokenizerError(
                f"BPE produced a symbol not in vocabulary for piece {piece!r}: {exc}"
            ) from exc
        if len(self._piece_cache) >= 262144:
            self._piece_cache.clear()
        self._piece_cache[piece] = result
        return result

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        out: list[int] = []
        pos = 0
        for match in self._pretoken_re.finditer(text):
            if match.start() > pos:
                out.extend(self._bpe_piece(text[pos : match.start()]))
            out.extend(self._bpe_piece(match.group(0)))
            pos = match.end()
        if pos < len(text):
            out.extend(self._bpe_piece(text[pos:]))
        return out

    def encode(self, text: str, *, add_bos: bool | None = None) -> list[int]:
        """Encode text with the official byte-level BPE pipeline.

        ``add_bos=None`` uses the model's add_bos_token setting. Chat templates include
        their own BOS literal, so render callers should pass ``add_bos=False``.
        """
        if add_bos is None:
            add_bos = self.config.add_bos_token
        ids: list[int] = [self.config.bos_id] if add_bos else []
        pos = 0
        if self._special_re is not None:
            for match in self._special_re.finditer(text):
                if match.start() > pos:
                    ids.extend(self._encode_plain(text[pos : match.start()]))
                ids.append(self._special_id_by_text[match.group(0)])
                pos = match.end()
        if pos < len(text):
            ids.extend(self._encode_plain(text[pos:]))
        return ids

    def decode(self, ids: Iterable[int], *, skip_special_tokens: bool = False) -> str:
        chunks: list[bytes] = []
        for token_id in ids:
            if not (0 <= token_id < len(self._tokens)):
                raise TokenizerError(f"token id out of range: {token_id}")
            if skip_special_tokens and token_id in self._special_ids:
                continue
            chunks.append(self.token_bytes(token_id))
        return b"".join(chunks).decode("utf-8", errors="replace")


class IncrementalDetokenizer:
    """Decode streamed token ids without emitting partial UTF-8 code points."""

    def __init__(self, tokenizer: MuseTokenizer, *, skip_special_tokens: bool = True) -> None:
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._pending_special: list[int] = []

    def push(self, token_id: int) -> str:
        tok = self._tokenizer
        if tok.is_special(token_id):
            if self._skip_special_tokens:
                return ""
            # Flush bytes first so output ordering is stable if specials are printed.
            prefix = self._utf8.decode(b"", final=False)
            return prefix + tok.token_text(token_id)
        return self._utf8.decode(tok.token_bytes(token_id), final=False)

    def finish(self) -> str:
        return self._utf8.decode(b"", final=True)
