"""Fast tokenizer for BiomedGPT: GPT-2 byte-level BPE with the fairseq id layout (biomedgpt/assets/vocab.json).

Identical ids to `biomedgpt.processing.Tokenizer` (tested). The 9,193 special tokens (<mask>, <code_i>, <bin_i>) are
ordinary vocabulary entries, registered as added tokens so they are never split by the BPE.
"""

from __future__ import annotations

import json
from pathlib import Path

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def build_backend(vocab_file: str | Path, merges_file: str | Path) -> Tokenizer:
    vocab = json.load(open(vocab_file, encoding="utf-8"))
    merges = [tuple(line.split()) for line in Path(merges_file).read_text(encoding="utf-8").split("\n")[1:] if line
              and not line.startswith("#version")]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, dropout=None, continuing_subword_prefix="",
                               end_of_word_suffix="", fuse_unk=False, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    # BiomedGPT source format [bos] ids [eos] (pairs: [bos] A [eos] B [eos]) in the backend itself, so transformers
    # 4.x and 5.x add the same special tokens
    tok.post_processor = processors.TemplateProcessing(single="<s> $A </s>", pair="<s> $A </s> $B </s>",
                                                       special_tokens=[("<s>", vocab["<s>"]), ("</s>", vocab["</s>"])])
    specials = [t for t in vocab if t.startswith(("<code_", "<bin_"))] + ["<mask>", "<s>", "<pad>", "</s>", "<unk>"]
    tok.add_special_tokens([AddedToken(t, normalized=False, special=True) for t in specials])
    return tok


class BiomedGPTTokenizer(PreTrainedTokenizerFast):
    model_input_names = ["input_ids", "attention_mask"]
    vocab_files_names = {"vocab_file": "vocab.json", "merges_file": "merges.txt"}

    def __init__(self, vocab_file: str | None = None, merges_file: str | None = None, tokenizer_file=None,
                 bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>", mask_token="<mask>",
                 add_bos_token: bool = True, add_eos_token: bool = True, **kwargs):
        if tokenizer_file is None:
            vocab_file = vocab_file or str(ASSETS / "vocab.json")
            merges_file = merges_file or str(ASSETS / "merges.txt")
            kwargs["tokenizer_object"] = build_backend(vocab_file, merges_file)
        kwargs.pop("tokenizer_object_", None)
        # add_bos_token / add_eos_token make transformers build the "<s> $A </s>" template (BiomedGPT source format)
        super().__init__(tokenizer_file=tokenizer_file, bos_token=bos_token, eos_token=eos_token, pad_token=pad_token,
                         unk_token=unk_token, mask_token=mask_token, add_bos_token=add_bos_token,
                         add_eos_token=add_eos_token, **kwargs)
        self.vocab_file, self.merges_file = vocab_file, merges_file

    @property
    def bin0(self) -> int:
        return self.convert_tokens_to_ids("<bin_0>")

    @property
    def code0(self) -> int:
        return self.convert_tokens_to_ids("<code_0>")

    @property
    def num_bins(self) -> int:
        return sum(1 for t in self.get_vocab() if t.startswith("<bin_"))

    @property
    def num_codes(self) -> int:
        return sum(1 for t in self.get_vocab() if t.startswith("<code_"))

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        """BiomedGPT source format: [bos] ids [eos] (used when `add_special_tokens=True`)."""
        out = [self.bos_token_id] + token_ids_0 + [self.eos_token_id]
        if token_ids_1 is not None:
            out = out + token_ids_1 + [self.eos_token_id]
        return out

    def _decode(self, token_ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces=None, **kwargs):
        """Drop bos/eos/pad when skipping specials, keep <bin>/<code>/<mask> literally (as biomedgpt.processing)."""
        if skip_special_tokens:
            drop = {self.bos_token_id, self.eos_token_id, self.pad_token_id}
            token_ids = [t for t in token_ids if t not in drop]
            skip_special_tokens = False
        return super()._decode(token_ids, skip_special_tokens=skip_special_tokens,
                               clean_up_tokenization_spaces=False, **kwargs)
