"""Hugging Face model classes for BiomedGPT.

`BiomedGPTForConditionalGeneration` wraps the PyTorch network of `biomedgpt.model` (the single implementation) in a
`PreTrainedModel` + `GenerationMixin`, so `from_pretrained` / `save_pretrained` / `generate` / `push_to_hub` work and
the saved `model.safetensors` + `config.json` are the same files `biomedgpt.model.BiomedGPT.from_pretrained` reads.

Inputs follow the encoder-decoder convention of transformers:
  input_ids (B, T) text tokens of the source ([bos] prompt [eos]); attention_mask (B, T)
  patch_images (B, 3, S, S), patch_masks (B,) bool             image(s) prepended to the text inside the encoder
  decoder_input_ids (B, L) starting with bos (= decoder_start_token_id); labels (B, L) with -100 or pad ignored
  decoder_attention_mask (B, L)                                 0 = pad; ragged decoder prompts are LEFT-padded by the
                                                               processor so generate() continues every prompt at its
                                                               own next position (identical to single-sample decoding)
  code_masks (B,) bool                                         sample emits <code_i> VQ tokens
`generate(**processor(...), num_beams=..., prefix_allowed_tokens_fn=...)` uses the transformers beam search;
`generate_native(...)` runs the fairseq-equivalent beam search of biomedgpt/generate.py (bit-identical to the original).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import GenerationMixin, PreTrainedModel
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.modeling_outputs import BaseModelOutput, Seq2SeqLMOutput

# transformers >= 5.24 names the generation cache `cache` (inputs and outputs) instead of `past_key_values`
_CACHE_FIELD = "cache" if "cache" in getattr(Seq2SeqLMOutput, "__dataclass_fields__", {}) else "past_key_values"

from biomedgpt.hf.configuration_biomedgpt import BiomedGPTConfig
from biomedgpt.model import BiomedGPT as CoreBiomedGPT
from biomedgpt.model import EncoderOutput


@dataclass
class BiomedGPTEncoderOutput(BaseModelOutput):
    """`last_hidden_state` plus the two tensors the decoder needs: padding mask and layer-normed position embeddings."""

    padding_mask: Optional[Tensor] = None
    position_embeddings: Optional[Tensor] = None

    def to_core(self) -> EncoderOutput:
        return EncoderOutput(self.last_hidden_state, self.padding_mask, self.position_embeddings)


class HFLayerCache:
    """Adapter: the `LayerCache` protocol of biomedgpt/model.py on a transformers `EncoderDecoderCache` (one layer)."""

    def __init__(self, cache: EncoderDecoderCache, layer_idx: int):
        self.cache, self.idx = cache, layer_idx

    @property
    def seq_len(self) -> int:
        return self.cache.self_attention_cache.get_seq_length(self.idx)

    def update_self(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        return self.cache.self_attention_cache.update(k, v, self.idx)

    def cross(self, compute: Callable[[], tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
        if self.cache.is_updated.get(self.idx):
            layer = self.cache.cross_attention_cache.layers[self.idx]
            return layer.keys, layer.values
        k, v = compute()
        self.cache.cross_attention_cache.update(k, v, self.idx)
        self.cache.is_updated[self.idx] = True
        return k, v


_SAMPLING_ARGS = ("top_k", "top_p", "typical_p", "min_p", "epsilon_cutoff", "eta_cutoff", "penalty_alpha",
                  "num_beam_groups", "diversity_penalty")
# accepted and ignored on the native path (no effect or already handled)
_IGNORED_GENERATE_KWARGS = {"do_sample", "pad_token_id", "eos_token_id", "bos_token_id", "decoder_start_token_id",
                            "use_cache", "output_scores", "return_dict_in_generate", "early_stopping",
                            "generation_config", "decoder_attention_mask", "code_masks", "patch_images_2",
                            "sample_patch_num", "synced_gpus", "min_length", "forced_eos_token_id",
                            "repetition_penalty", "max_time", "stopping_criteria", "logits_processor"}


class _PrefixAllowedAdapter:
    """Marks a transformers `prefix_allowed_tokens_fn(batch_id, input_ids)` so biomedgpt/generate.py calls it with the
    full decoder ids and the original sentence index (see `_apply_constraints`, `hf_style`)."""

    hf_style = True

    def __init__(self, fn: Callable, lead_pads: Optional[list[int]] = None, pad_id: int = 1):
        self.fn, self.lead, self.pad = fn, lead_pads, pad_id

    def __call__(self, batch_id: int, input_ids: Tensor) -> list[int]:
        ids = input_ids[input_ids.ne(self.pad)]  # native layout: [bos] prompt generated (right-padded)
        if self.lead and self.lead[batch_id]:  # transformers layout for left-padded prompts: pad.. [bos] prompt gen
            ids = torch.cat([ids.new_full((self.lead[batch_id],), self.pad), ids])
        return list(self.fn(batch_id, ids))


class BiomedGPTPreTrainedModel(PreTrainedModel):
    config_class = BiomedGPTConfig
    base_model_prefix = ""
    main_input_name = "input_ids"
    supports_gradient_checkpointing = True
    _supports_cache_class = True
    _tied_weights_keys = {"decoder.embed_tokens.weight": "encoder.embed_tokens.weight",
                          "decoder.output_projection.weight": "encoder.embed_tokens.weight"}

    def _init_weights(self, module):  # the core modules initialise themselves (BERT-style init in BiomedGPT.__init__)
        pass


class BiomedGPTEncoderWrapper:
    """What `GenerationMixin` calls through `get_encoder()`: text ids + optional images -> encoder output.
    A plain object (not an nn.Module) so the encoder parameters are registered only once, under `encoder.`."""

    main_input_name = "input_ids"

    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, input_ids: Tensor, attention_mask: Optional[Tensor] = None, patch_images: Optional[Tensor] = None,
                patch_masks: Optional[Tensor] = None, patch_images_2: Optional[Tensor] = None,
                sample_patch_num: Optional[int] = None, **kwargs) -> BiomedGPTEncoderOutput:
        if patch_images is not None and patch_masks is None:
            patch_masks = torch.ones(patch_images.size(0), dtype=torch.bool, device=patch_images.device)
        out = self.encoder(input_ids, patch_images, patch_masks, patch_images_2, sample_patch_num)
        return BiomedGPTEncoderOutput(last_hidden_state=out.hidden, padding_mask=out.padding_mask,
                                      position_embeddings=out.pos_embed)


class BiomedGPTForConditionalGeneration(BiomedGPTPreTrainedModel, GenerationMixin):
    def __init__(self, config: BiomedGPTConfig):
        super().__init__(config)
        net = CoreBiomedGPT(config.to_core())
        self.encoder = net.encoder
        self.decoder = net.decoder
        self.encoder.main_input_name = "input_ids"  # read by GenerationMixin._prepare_model_inputs
        object.__setattr__(self, "_core", net)  # not a registered sub-module: same parameters, no duplicate keys
        object.__setattr__(self, "_encoder_wrapper", BiomedGPTEncoderWrapper(self.encoder))
        self.post_init()

    # -- plumbing -----------------------------------------------------------------------------------------------------
    @property
    def core(self) -> CoreBiomedGPT:
        return self._core

    def get_encoder(self):
        return self._encoder_wrapper

    def get_decoder(self):
        return self.decoder

    def get_input_embeddings(self):
        return self.encoder.embed_tokens

    def set_input_embeddings(self, value):
        self.encoder.embed_tokens = value
        self.decoder.embed_tokens = value
        self.decoder.output_projection.weight = value.weight

    def get_output_embeddings(self):
        return self.decoder.output_projection

    def tie_weights(self, missing_keys=None, *args, **kwargs):  # noqa: D401 - signature follows transformers
        self.decoder.embed_tokens = self.encoder.embed_tokens
        self.decoder.output_projection.weight = self.encoder.embed_tokens.weight
        if missing_keys is not None:  # transformers >= 5: the tied copies are not missing from the checkpoint
            for key in self._tied_weights_keys:
                missing_keys.discard(key)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.encoder.cfg.gradient_checkpointing = True
        self.decoder.cfg.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        self.encoder.cfg.gradient_checkpointing = False
        self.decoder.cfg.gradient_checkpointing = False

    # -- forward ------------------------------------------------------------------------------------------------------
    def forward(self, input_ids: Optional[Tensor] = None, attention_mask: Optional[Tensor] = None,
                patch_images: Optional[Tensor] = None, patch_masks: Optional[Tensor] = None,
                patch_images_2: Optional[Tensor] = None, decoder_input_ids: Optional[Tensor] = None,
                decoder_attention_mask: Optional[Tensor] = None, encoder_outputs: Optional[Any] = None,
                past_key_values: Optional[EncoderDecoderCache] = None, labels: Optional[Tensor] = None,
                code_masks: Optional[Tensor] = None, sample_patch_num: Optional[int] = None,
                use_cache: Optional[bool] = None, return_dict: Optional[bool] = None, **kwargs) -> Seq2SeqLMOutput:
        if encoder_outputs is None:
            encoder_outputs = self.get_encoder()(input_ids, attention_mask, patch_images, patch_masks, patch_images_2,
                                                 sample_patch_num)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BiomedGPTEncoderOutput(*encoder_outputs)
        elif not isinstance(encoder_outputs, BiomedGPTEncoderOutput):
            encoder_outputs = BiomedGPTEncoderOutput(**encoder_outputs)
        enc = encoder_outputs.to_core()
        if past_key_values is None:
            past_key_values = kwargs.pop("cache", None)
        if decoder_input_ids is None:
            if labels is None:
                raise ValueError("decoder_input_ids or labels required")
            decoder_input_ids = self.shift_tokens_right(labels)
        cache = None
        if past_key_values is not None:
            if not isinstance(past_key_values, EncoderDecoderCache):
                past_key_values = EncoderDecoderCache(DynamicCache(), DynamicCache())
            cache = [HFLayerCache(past_key_values, i) for i in range(len(self.decoder.layers))]
        dec_pad = decoder_attention_mask.eq(0) if decoder_attention_mask is not None else None
        logits = self.decoder(decoder_input_ids, enc, code_masks, cache, tokens_are_new=cache is not None,
                              padding_mask=dec_pad)
        loss = None
        if labels is not None:
            target = labels.masked_fill(labels == -100, self.config.pad_token_id)
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), target.view(-1),
                                   ignore_index=self.config.pad_token_id)
        return Seq2SeqLMOutput(loss=loss, logits=logits, encoder_last_hidden_state=encoder_outputs.last_hidden_state,
                               **{_CACHE_FIELD: past_key_values})

    def shift_tokens_right(self, labels: Tensor) -> Tensor:
        """labels (… [eos], pad) -> decoder input ([bos] …): BiomedGPT convention prev_output = [bos] + target[:-1]."""
        pad, bos = self.config.pad_token_id, self.config.decoder_start_token_id
        shifted = labels.new_full(labels.shape, pad)
        shifted[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] == -100, pad)
        shifted[:, 0] = bos
        return shifted

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, encoder_outputs=None,
                                      **kwargs):
        if past_key_values is not None:  # transformers < 5.24; newer versions pass the cache as `cache` (in kwargs)
            kwargs["past_key_values"] = past_key_values
        inputs = super().prepare_inputs_for_generation(input_ids, attention_mask=attention_mask,
                                                       encoder_outputs=encoder_outputs, **kwargs)
        for key in ("patch_images", "patch_masks", "patch_images_2", "sample_patch_num"):
            inputs.pop(key, None)  # consumed by the encoder already
        return inputs

    def _prepare_encoder_decoder_kwargs_for_generation(self, inputs_tensor, model_kwargs, model_input_name,
                                                       generation_config):
        model_kwargs = super()._prepare_encoder_decoder_kwargs_for_generation(inputs_tensor, model_kwargs,
                                                                              model_input_name, generation_config)
        return model_kwargs

    # -- generation: native (fairseq-faithful) beam search by default -----------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids: Optional[Tensor] = None, patch_images: Optional[Tensor] = None,
                 patch_masks: Optional[Tensor] = None, decoder_input_ids: Optional[Tensor] = None,
                 attention_mask: Optional[Tensor] = None, use_native: bool = True, num_beams: int = 1,
                 max_new_tokens: Optional[int] = None, max_length: Optional[int] = None, min_new_tokens: int = 1,
                 length_penalty: float = 1.0, normalize_scores: bool = True, no_repeat_ngram_size: int = 0,
                 temperature: float = 1.0, prefix_allowed_tokens_fn=None, allowed_tokens_fn=None,
                 constraint_range: Optional[tuple[int, int]] = None, gen_code: bool = False,
                 num_return_sequences: int = 1, return_scores: bool = False, **kwargs):
        """Generate with the **native beam search of biomedgpt/generate.py** (bit-identical to the original fairseq
        SequenceGenerator: this is the path that reproduces the paper numbers). Accepts the usual transformers
        arguments (`num_beams`, `max_new_tokens`, `length_penalty`, `no_repeat_ngram_size`,
        `prefix_allowed_tokens_fn`, `num_return_sequences`) and the native ones (`allowed_tokens_fn`,
        `constraint_range`, `normalize_scores`, `gen_code`). `decoder_input_ids` ([bos] + prompt) are forced as the
        decoder prefix (prompt_type src / prev_output). Returns (B * num_return_sequences, L) ids starting with bos,
        right-padded with pad, like transformers' `generate`.

        `use_native=False` runs transformers' own `GenerationMixin.generate` (its beam search differs in length
        normalisation and tie-breaking; greedy decoding is identical)."""
        if not use_native:
            return super().generate(input_ids=input_ids, patch_images=patch_images, patch_masks=patch_masks,
                                    decoder_input_ids=decoder_input_ids, attention_mask=attention_mask,
                                    num_beams=num_beams, max_new_tokens=max_new_tokens, max_length=max_length,
                                    min_new_tokens=min_new_tokens, length_penalty=length_penalty,
                                    no_repeat_ngram_size=no_repeat_ngram_size, temperature=temperature,
                                    prefix_allowed_tokens_fn=prefix_allowed_tokens_fn,
                                    num_return_sequences=num_return_sequences, **kwargs)
        bos, pad = self.config.bos_token_id, self.config.pad_token_id
        prefix, lead = None, None
        if decoder_input_ids is not None:
            # accept right-padded ([bos] prompt pad..) or LEFT-padded (pad.. [bos] prompt) decoder prompts: the native
            # search wants the prompt without bos, right-padded; the left pads are kept for hooks and the output layout
            rows, lead = [], []
            for row in decoder_input_ids:
                n_lead = int(row.ne(pad).long().argmax()) if row.ne(pad).any() else 0
                toks = row[row.ne(pad)]
                toks = toks[1:] if toks.numel() and toks[0] == bos else toks
                rows.append(toks)
                lead.append(n_lead)
            plen_max = max(t.numel() for t in rows)
            if plen_max > 0:
                prefix = torch.full((len(rows), plen_max), pad, dtype=torch.long, device=decoder_input_ids.device)
                for i, t in enumerate(rows):
                    prefix[i, : t.numel()] = t
        plen = prefix.size(1) if prefix is not None else 0
        if max_new_tokens is None:
            # fairseq's default is max_len_b = 200 new tokens; transformers' max_length (20 incl. the prompt) would
            # leave a 19-token VQA prompt one generated token
            max_new_tokens = 200 if max_length is None else max(1, max_length - 1 - plen)
        sampling = {k: v for k, v in kwargs.items() if k in _SAMPLING_ARGS and v not in (None, False)}
        if kwargs.get("do_sample"):
            sampling["do_sample"] = True
        if sampling:
            raise ValueError(f"sampling arguments {sorted(sampling)} are not supported by the native beam search; "
                             "pass use_native=False for transformers' sampling, or drop them")
        unknown = {k for k in kwargs if k not in _IGNORED_GENERATE_KWARGS}
        if unknown:
            raise TypeError(f"unexpected generate() arguments for the native path: {sorted(unknown)} "
                            "(use_native=False forwards everything to transformers)")
        allowed = allowed_tokens_fn
        if allowed is None and prefix_allowed_tokens_fn is not None:
            # adapt transformers' (batch_id, input_ids) -> allowed ids to the native search: the hook receives the ids
            # transformers would have passed (incl. any left padding of the prompt) and the original sentence index
            allowed = _PrefixAllowedAdapter(prefix_allowed_tokens_fn, lead, pad)
        hyps = self._core.generate(input_ids, patch_images, patch_masks, beam_size=num_beams,
                                   max_len=plen + max_new_tokens, min_len=min_new_tokens, len_penalty=length_penalty,
                                   normalize_scores=normalize_scores, temperature=temperature,
                                   no_repeat_ngram_size=no_repeat_ngram_size, prefix_tokens=prefix,
                                   allowed_tokens_fn=allowed, constraint_range=constraint_range, gen_code=gen_code,
                                   return_scores=True)
        n_ret = min(num_return_sequences, num_beams)
        # transformers layout: a left-padded prompt keeps its leading pads in the output
        seqs = [[pad] * (lead[b] if lead else 0) + [bos] + toks.tolist()
                for b, sent in enumerate(hyps) for toks, _ in sent[:n_ret]]
        scores = [score for sent in hyps for _, score in sent[:n_ret]]
        out = torch.full((len(seqs), max(len(q) for q in seqs)), pad, dtype=torch.long, device=input_ids.device)
        for i, q in enumerate(seqs):
            out[i, : len(q)] = torch.tensor(q, device=input_ids.device)
        if return_scores:
            return out, torch.tensor(scores, device=input_ids.device)
        return out

    @torch.no_grad()
    def generate_native(self, input_ids: Tensor, patch_images: Optional[Tensor] = None,
                        patch_masks: Optional[Tensor] = None, **kw):
        """Direct access to biomedgpt/generate.py (returns per-sample lists of hypotheses). kw: beam_size, max_len,
        prefix_tokens, allowed_tokens_fn, constraint_range, no_repeat_ngram_size, len_penalty, normalize_scores."""
        return self._core.generate(input_ids, patch_images, patch_masks, **kw)

    # -- interop with core checkpoints -------------------------------------------------------------------------------
    @classmethod
    def from_core_checkpoint(cls, path: str, **config_extra) -> BiomedGPTForConditionalGeneration:
        """Load a directory written by `biomedgpt.model.BiomedGPT.save_pretrained` / `python -m biomedgpt.convert`."""
        import json
        import os

        raw = json.load(open(os.path.join(path, "config.json")))
        cfg = BiomedGPTConfig(**{k: v for k, v in raw.items() if k not in ("model_type", "train_config", "weights",
                                                                           "source_arch")}, **config_extra)
        model = cls(cfg)
        model.load_state_dict(CoreBiomedGPT.from_pretrained(path).state_dict(), strict=False)
        model.tie_weights()
        return model
