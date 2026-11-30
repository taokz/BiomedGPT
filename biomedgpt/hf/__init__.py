"""Hugging Face integration. Importing this module registers BiomedGPT with the Auto* classes:

    import biomedgpt.hf
    model = AutoModelForSeq2SeqLM.from_pretrained("path/or/hub-id")
    processor = AutoProcessor.from_pretrained("path/or/hub-id")
"""

import inspect

from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageTextToText,
    AutoModelForSeq2SeqLM,
    AutoProcessor,
    AutoTokenizer,
)

from biomedgpt.hf.configuration_biomedgpt import BiomedGPTConfig
from biomedgpt.hf.image_processing_biomedgpt import BiomedGPTImageProcessor
from biomedgpt.hf.modeling_biomedgpt import BiomedGPTForConditionalGeneration, BiomedGPTPreTrainedModel
from biomedgpt.hf.processing_biomedgpt import TASK_TOKENS, BiomedGPTProcessor
from biomedgpt.hf.tokenization_biomedgpt import BiomedGPTTokenizer


def register(exist_ok: bool = True) -> None:
    AutoConfig.register("biomedgpt", BiomedGPTConfig, exist_ok=exist_ok)
    AutoModel.register(BiomedGPTConfig, BiomedGPTForConditionalGeneration, exist_ok=exist_ok)
    AutoModelForSeq2SeqLM.register(BiomedGPTConfig, BiomedGPTForConditionalGeneration, exist_ok=exist_ok)
    AutoModelForImageTextToText.register(BiomedGPTConfig, BiomedGPTForConditionalGeneration, exist_ok=exist_ok)
    try:  # transformers >= 5
        AutoTokenizer.register(BiomedGPTConfig, tokenizer_class=BiomedGPTTokenizer, exist_ok=exist_ok)
    except TypeError:  # transformers 4.x
        AutoTokenizer.register(BiomedGPTConfig, fast_tokenizer_class=BiomedGPTTokenizer, exist_ok=exist_ok)
    if "image_processor_classes" in inspect.signature(AutoImageProcessor.register).parameters:  # transformers >= 5
        # the image processor works with PIL and torch alone, so it serves both backends
        AutoImageProcessor.register(BiomedGPTConfig, exist_ok=exist_ok, image_processor_classes={
            "torchvision": BiomedGPTImageProcessor, "pil": BiomedGPTImageProcessor})
    else:
        AutoImageProcessor.register(BiomedGPTConfig, slow_image_processor_class=BiomedGPTImageProcessor,
                                    exist_ok=exist_ok)
    AutoProcessor.register(BiomedGPTConfig, BiomedGPTProcessor, exist_ok=exist_ok)


register()

__all__ = ["BiomedGPTConfig", "BiomedGPTForConditionalGeneration", "BiomedGPTPreTrainedModel", "BiomedGPTProcessor",
           "BiomedGPTTokenizer", "BiomedGPTImageProcessor", "TASK_TOKENS", "register"]
