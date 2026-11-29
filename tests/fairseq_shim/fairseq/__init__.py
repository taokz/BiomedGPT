"""Minimal stand-in for the parts of fairseq that models/ofa/*.py and models/sequence_generator.py import, so the
tests can run the ORIGINAL model and beam-search code of this repository without installing fairseq (which needs
Python <= 3.10 and a compiler).

Only the training / infrastructure pieces are replaced (register_model no-op, identity fsdp_wrap / quant_noise /
checkpoint_wrapper, plain LayerNorm and dropout, the few `utils` helpers). Everything else - `search`,
`ngram_repeat_block`, `token_generation_constraints`, `incremental_decoding_utils` - is loaded from the vendored
fairseq of this repository (fairseq/fairseq/), unchanged.
"""
import os

__path__.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "fairseq", "fairseq")))

from . import utils  # noqa: E402,F401
from . import search  # noqa: E402,F401
