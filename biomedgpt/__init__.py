"""Fairseq-free BiomedGPT for inference.

    biomedgpt.model       the encoder-decoder network in plain PyTorch (same parameter names as the fairseq checkpoints)
    biomedgpt.generate    beam search numerically equivalent to models/sequence_generator.py (attached as .generate)
    biomedgpt.processing  GPT-2 BPE with the fairseq id layout, image preprocessing, <bin> box quantisation
    biomedgpt.tasks       the prompt / target / decoding conventions of every task (data/*/*_dataset.py)
    biomedgpt.hf          transformers classes (AutoModelForSeq2SeqLM / AutoProcessor / AutoTokenizer)
    biomedgpt.convert     fairseq .pt / PanaceaAI checkpoints -> Hugging Face directory (python -m biomedgpt.convert)
    biomedgpt.embeddings  image / text embeddings from the encoder, 3D slice aggregation

The fairseq code in this repository (models/, tasks/, train.py, evaluate.py) is untouched and remains the reference.
"""

__version__ = "1.0.0"
