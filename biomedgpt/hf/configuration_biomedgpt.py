"""Hugging Face `PreTrainedConfig` for BiomedGPT. Field names equal `biomedgpt.model.BiomedGPTConfig` so the same
config.json is read by both `biomedgpt.model.BiomedGPT.from_pretrained` and `transformers.AutoModel`."""

from __future__ import annotations

from dataclasses import fields

try:  # transformers >= 5
    from transformers import PreTrainedConfig
except ImportError:  # transformers 4.x
    from transformers import PretrainedConfig as PreTrainedConfig

from biomedgpt.model import CONFIGS
from biomedgpt.model import BiomedGPTConfig as CoreConfig

CORE_FIELDS = tuple(f.name for f in fields(CoreConfig))


class BiomedGPTConfig(PreTrainedConfig):
    model_type = "biomedgpt"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"hidden_size": "d_model", "num_attention_heads": "num_heads",
                     "num_hidden_layers": "encoder_layers"}

    def __init__(self, size: str | None = None, patch_image_size: int = 480, max_src_length: int = 128,
                 max_tgt_length: int = 30, imagenet_default_mean_and_std: bool = False, prompt_type: str = "none",
                 add_object: bool = False, max_object_length: int = 30, **kwargs):
        core_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in CORE_FIELDS}
        if size is not None:
            core_kwargs = {**CONFIGS[size], **core_kwargs}
        core = CoreConfig(**core_kwargs)
        for name in CORE_FIELDS:
            setattr(self, name, getattr(core, name))
        self.size = size
        # processing-time settings carried with the checkpoint (task-level args of the original scripts)
        self.patch_image_size = patch_image_size
        self.max_src_length = max_src_length
        self.max_tgt_length = max_tgt_length
        self.imagenet_default_mean_and_std = imagenet_default_mean_and_std
        self.prompt_type = prompt_type
        self.add_object = add_object
        self.max_object_length = max_object_length
        kwargs.setdefault("is_encoder_decoder", True)
        kwargs.setdefault("decoder_start_token_id", core.bos_token_id)
        kwargs.setdefault("forced_eos_token_id", None)
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(pad_token_id=core.pad_token_id, bos_token_id=core.bos_token_id,
                         eos_token_id=core.eos_token_id, **kwargs)

    def to_core(self) -> CoreConfig:
        return CoreConfig(**{name: getattr(self, name) for name in CORE_FIELDS})

    @classmethod
    def from_core(cls, core: CoreConfig, **extra) -> BiomedGPTConfig:
        return cls(**core.to_dict(), **extra)
