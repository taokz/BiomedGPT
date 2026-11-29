"""Closed-set decoding constraints (BiomedGPT utils/trie.py + the trie usage in tasks/*.py and sequence_generator.py).

A `CandidateSet` holds the answer vocabulary of a closed-set task (VQA answers, MedMNIST class names, NLI labels).
It provides:
  * `allowed_next(prefix)`         -> token ids that may follow `prefix` (= [bos] + generated tokens), for beam search
  * `constraint_mask(prev_output)` -> (T, V) bool mask used by the training loss (vqa_gen_dataset.py:203-210)
  * `candidate_tokens()`           -> the encoded candidates for exhaustive "allcand" scoring
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import torch
from torch import Tensor


class Trie:
    """Prefix tree over token ids. `get_next_layer(prefix)` returns the children of the prefix node, or `[eos]`
    when the prefix leaves the tree (utils/trie.py)."""

    def __init__(self, eos: int):
        self.root: dict = {}
        self.eos = eos

    def insert(self, ids: Iterable[int]) -> None:
        cur = self.root
        for t in ids:
            cur = cur.setdefault(int(t), {})

    def get_next_layer(self, ids: Iterable[int]) -> list[int]:
        cur = self.root
        for t in ids:
            cur = cur.get(int(t))
            if cur is None:
                return [self.eos]
        return list(cur.keys())


class CandidateSet:
    """Answer vocabulary of a closed-set task, encoded as [bos] + bpe(" " + answer) + [eos] (vqa_gen.py:137-183)."""

    def __init__(self, answers: Sequence[str], tokenizer, vocab_size: int | None = None):
        self.tok = tokenizer
        self.vocab_size = vocab_size or len(tokenizer)
        self.answers = list(dict.fromkeys(answers))  # keep order, drop duplicates
        self.trie = Trie(tokenizer.eos_id)
        self.encoded: list[list[int]] = []
        for ans in self.answers:
            ids = tokenizer.encode(" " + ans)
            self.encoded.append(ids)
            self.trie.insert([tokenizer.bos_id] + ids + [tokenizer.eos_id])

    def __len__(self) -> int:
        return len(self.answers)

    def allowed_next(self, prefix: Sequence[int]) -> list[int]:
        return self.trie.get_next_layer(prefix)

    def constraint_mask(self, prev_output: Sequence[int], answer_start: int = 1) -> Tensor:
        """(T, V) bool: row t = tokens allowed as target at decoder position t. Positions before `answer_start`
        (prompt tokens whose targets are padding) stay all-False; the first answer position is predicted from [bos].
        Mirrors vqa_gen_dataset.py:203-210 / image_classify_dataset.py:180-186 / mnli_dataset.py:455-459."""
        prev = list(prev_output)
        mask = torch.zeros(len(prev), self.vocab_size, dtype=torch.bool)
        for t in range(answer_start - 1, len(prev)):
            prefix = [self.tok.bos_id] + prev[answer_start:t + 1]
            mask[t, self.allowed_next(prefix)] = True
        return mask

    def candidate_tokens(self) -> list[list[int]]:
        return [list(ids) for ids in self.encoded]

    def index_of(self, answer: str) -> int:
        return self.answers.index(answer)


def constraint_range_mask(vocab_size: int, start: int, end: int) -> Tensor:
    """(V,) bool: ids 0-3 and [start, end) allowed (label_smoothed_cross_entropy.py constraint_range)."""
    m = torch.zeros(vocab_size, dtype=torch.bool)
    m[:4] = True
    m[start:end] = True
    return m
