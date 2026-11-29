"""Text noising used by BiomedGPT pretraining (BART-style text infilling) and summarisation.

Ported from /home/user/BiomedGPT/data/pretrain_data/unify_dataset.py (UnifyDataset) and
data/nlg_data/summary_dataset.py. All sampling goes through a private `torch.Generator`, so results are
deterministic given a seed and match the original when the original's global torch RNG is seeded identically.
"""

from __future__ import annotations

import math
import random
from typing import Optional

import torch
from torch import Tensor

from biomedgpt.processing import Tokenizer

PROMPT = ' what is the complete text of " "?'  # unify_dataset.py:376


def _span_distribution(poisson_lambda: float) -> Tensor:
    """Truncated Poisson pmf over span lengths (unify_dataset.py:182-195); normalised like Categorical."""
    e_minus_l, l_pow, fact, ps = math.exp(-poisson_lambda), 1.0, 1, []
    for k in range(128):
        ps.append(e_minus_l * l_pow / fact)
        l_pow *= poisson_lambda
        fact *= k + 1
        if ps[-1] < 0.0000001:
            break
    t = torch.FloatTensor(ps)
    return t / t.sum(-1, keepdim=True)


class TextInfiller:
    """`UnifyDataset.add_whole_word_mask` + `add_insertion_noise` (unify_dataset.py:487-617).

    Defaults follow UnifyConfig (unify_task.py): mask_ratio 0.3, random_ratio 0.0, span-poisson(3), replace_length 1.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        mask_ratio: float = 0.3,
        random_ratio: float = 0.0,
        poisson_lambda: float = 3.0,
        replace_length: int = 1,
        mask_length: str = "span-poisson",
        seed: Optional[int] = None,
    ):
        if replace_length not in (-1, 0, 1):
            raise ValueError(f"invalid arg: replace_length={replace_length}")  # unify_dataset.py:164
        if mask_length not in ("subword", "word", "span-poisson"):
            raise ValueError(f"invalid arg: mask-length={mask_length}")
        if mask_length == "subword" and replace_length not in (0, 1):
            raise ValueError("if using subwords, use replace-length=1 or 0")
        self.tok = tokenizer
        self.mask_ratio, self.random_ratio = mask_ratio, random_ratio
        self.replace_length, self.mask_length = replace_length, mask_length
        self.mask_idx = tokenizer.mask_id
        # random replacement ids: randint(4, len(dict) - code_dict_size - num_bins) (unify_dataset.py:546)
        self.random_high = len(tokenizer) - tokenizer.num_codes - tokenizer.num_bins
        self.span_probs = _span_distribution(poisson_lambda) if mask_length == "span-poisson" else None
        self._word_start = torch.tensor([bool(tokenizer.is_beginning_of_word(i)) for i in range(len(tokenizer))])
        self.gen = torch.Generator()
        if seed is not None:
            self.gen.manual_seed(seed)

    def seed(self, seed: int) -> None:
        self.gen.manual_seed(seed)

    def _sample_lengths(self, n: int) -> Tensor:
        # Categorical.sample == multinomial(probs, n, replacement=True)
        return torch.multinomial(self.span_probs.reshape(1, -1), n, True, generator=self.gen).T.reshape(n)

    def _randint(self, n: int) -> Tensor:
        return torch.randint(4, self.random_high, size=(n,), generator=self.gen)

    def word_starts(self, source: Tensor) -> Tensor:
        """unify_dataset.py:477-485: 1 where a token begins a word; bos/eos excluded."""
        is_ws = self._word_start[source].clone().long() if self.mask_length != "subword" else torch.ones(source.size())
        is_ws[0] = 0
        is_ws[-1] = 0
        return is_ws

    def mask(self, ids: list[int]) -> list[int]:
        """Noise a full token list including bos and eos (like `text_item`); returns the noised list."""
        return self._mask(torch.tensor(ids, dtype=torch.long), self.mask_ratio).tolist()

    def _mask(self, source: Tensor, p: float) -> Tensor:
        is_word_start = self.word_starts(source)
        num_to_mask = int(math.ceil(is_word_start.float().sum() * p))
        num_inserts = 0
        if num_to_mask == 0:
            return source
        if self.span_probs is not None:
            lengths = self._sample_lengths(num_to_mask)
            cum_length = torch.cumsum(lengths, 0)
            while cum_length[-1] < num_to_mask:  # make sure we have enough to mask
                lengths = torch.cat([lengths, self._sample_lengths(num_to_mask)], dim=0)
                cum_length = torch.cumsum(lengths, 0)
            i = 0  # trim to masking budget
            while cum_length[i] < num_to_mask:
                i += 1
            lengths[i] = num_to_mask - (0 if i == 0 else cum_length[i - 1])
            num_to_mask = i + 1
            lengths = lengths[:num_to_mask]
            lengths = lengths[lengths > 0]  # 0-length spans become insertions
            num_inserts = num_to_mask - lengths.size(0)
            num_to_mask -= num_inserts
            if num_to_mask == 0:
                return self.add_insertion_noise(source, num_inserts / source.size(0))
        else:
            lengths = torch.ones((num_to_mask,)).long()
        word_starts = is_word_start.nonzero(as_tuple=False)
        indices = word_starts[torch.randperm(word_starts.size(0), generator=self.gen)[:num_to_mask]].squeeze(1)
        mask_random = torch.FloatTensor(num_to_mask).uniform_(generator=self.gen) < self.random_ratio

        source_length = source.size(0)
        to_keep = torch.ones(source_length, dtype=torch.bool)
        is_word_start[-1] = 255  # acts as a long length, so spans don't go over the end of doc
        if self.replace_length == 0:
            to_keep[indices] = 0
        else:  # keep index, but replace it with [MASK]
            source[indices] = self.mask_idx
            source[indices[mask_random]] = self._randint(int(mask_random.sum()))

        if self.span_probs is not None:
            lengths -= 1
            while indices.size(0) > 0:
                lengths -= is_word_start[indices + 1].long()
                uncompleted = lengths >= 0
                indices = indices[uncompleted] + 1
                mask_random = mask_random[uncompleted]
                lengths = lengths[uncompleted]
                self._apply_rest(source, to_keep, indices, mask_random)
        else:
            while indices.size(0) > 0:
                uncompleted = is_word_start[indices + 1] == 0
                indices = indices[uncompleted] + 1
                mask_random = mask_random[uncompleted]
                self._apply_rest(source, to_keep, indices, mask_random)

        source = source[to_keep]
        if num_inserts > 0:
            source = self.add_insertion_noise(source, num_inserts / source.size(0))
        return source

    def _apply_rest(self, source: Tensor, to_keep: Tensor, indices: Tensor, mask_random: Tensor) -> None:
        if self.replace_length != -1:  # delete token
            to_keep[indices] = 0
        else:  # keep index, but replace it with [MASK]
            source[indices] = self.mask_idx
            source[indices[mask_random]] = self._randint(int(mask_random.sum()))

    def add_insertion_noise(self, tokens: Tensor, p: float) -> Tensor:
        """unify_dataset.py:594-613: insert ceil(len*p) <mask> (or random) tokens at random inner positions."""
        if p == 0.0:
            return tokens
        num_tokens = len(tokens)
        n = int(math.ceil(num_tokens * p))
        noise_indices = torch.randperm(num_tokens + n - 2, generator=self.gen)[:n] + 1
        noise_mask = torch.zeros(size=(num_tokens + n,), dtype=torch.bool)
        noise_mask[noise_indices] = 1
        result = torch.LongTensor(n + len(tokens)).fill_(-1)
        num_random = int(math.ceil(n * self.random_ratio))
        result[noise_indices[num_random:]] = self.mask_idx
        result[noise_indices[:num_random]] = self._randint(num_random)
        result[~noise_mask] = tokens
        return result


def text_infill_example(
    tokenizer: Tokenizer,
    text: str,
    infiller: TextInfiller,
    max_len: int = 512,
    keep_last: int = 256,
    prompt: str = PROMPT,
) -> tuple[list[int], list[int]]:
    """`UnifyDataset.process_pure_text` (unify_dataset.py:362-394) for one text.

    Returns (source_ids, target_ids): source = bos + prompt[:-2] + masked[1:-1] + prompt[-2:] + eos,
    target = original tokens + eos. The decoder input ("prev_output_tokens") is `[tokenizer.bos_id] + target[:-1]`.
    """
    text = text.strip().lower()
    ids = tokenizer.encode(f" {text}", max_len=max_len)[-keep_last:]
    text_item = [tokenizer.bos_id, *ids, tokenizer.eos_id]
    masked = infiller.mask(list(text_item))
    prefix = tokenizer.encode(prompt)
    src = [tokenizer.bos_id, *prefix[:-2], *masked[1:-1], *prefix[-2:], tokenizer.eos_id]
    return src, [*text_item[1:-1], tokenizer.eos_id]


def noise_decoder_input(ids: list[int], noise_ratio: float, tokenizer: Tokenizer, rng: torch.Generator) -> list[int]:
    """`SummaryDataset.add_noise_to_tgt` (summary_dataset.py:117-122): replace each token with prob `noise_ratio`
    by a random id in [4, len(dict) - code_dict_size - num_bins). `ids` excludes bos/eos."""
    t = torch.tensor(ids, dtype=torch.long)
    noisy = torch.FloatTensor(t.size(0)).uniform_(generator=rng) < noise_ratio
    high = len(tokenizer) - tokenizer.num_codes - tokenizer.num_bins
    t[noisy] = torch.randint(4, high, size=(int(noisy.sum()),), generator=rng)
    return t.tolist()


class NegativeSampler:
    """`UnifyDataset.get_negative_caption` / `get_negative_answer` (unify_dataset.py:239-265).

    `ans2type` defaults to the inverse of `type2ans` (answer -> type). Note: like the original, the digit rule
    returns an int and its `answer != 0` test is always true for str answers.
    """

    def __init__(
        self,
        all_captions: list[str],
        all_objects: list[str],
        type2ans: dict[str, list[str]],
        rng: Optional[random.Random] = None,
        ans2type: Optional[dict[str, str]] = None,
    ):
        self.all_captions, self.all_objects, self.type2ans = all_captions, all_objects, type2ans
        self.rng = rng or random.Random()
        if ans2type is None:
            ans2type = {a: t for t, answers in type2ans.items() for a in answers}
        self.ans2type = ans2type

    def negative_caption(self, caption: str, gt_objects: Optional[str]) -> str:
        prob = self.rng.random()
        if gt_objects is not None and gt_objects != "" and prob > 0.6:
            gt_object = self.rng.choice(gt_objects.strip().split("&&"))
            neg = self.rng.choice(self.all_objects[:-1])
            neg = self.all_objects[-1] if neg == gt_object else neg
            return caption.replace(gt_object, neg)
        return self.rng.choice(self.all_captions)

    def negative_answer(self, answer: str, conf: float):
        prob = self.rng.random()
        if conf > (prob + 0.1) and answer in self.ans2type:
            typ = self.ans2type[answer]
            if typ == "how many" and answer.isdigit() and prob > 0.5:
                return int(answer) + self.rng.choice([-1, 1]) if answer != 0 else 1
            return self._pick(self.type2ans[typ], answer)
        return self._pick(self.type2ans["other"], answer)

    def _pick(self, answers: list[str], answer: str) -> str:
        neg = self.rng.choice(answers[:-1])
        return answers[-1] if neg == answer else neg
