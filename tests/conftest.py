import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))


def pytest_configure(config):
    config.addinivalue_line("markers", "real_weights: needs downloaded checkpoints (skipped when absent)")


@pytest.fixture(scope="session")
def tiny_cfg():
    from biomedgpt.model import BiomedGPTConfig

    return BiomedGPTConfig(d_model=32, ffn_dim=64, encoder_layers=2, decoder_layers=2, num_heads=4, vocab_size=200,
                           token_bucket_size=16, image_bucket_size=6, code_image_size=32, orig_patch_image_size=64,
                           code_dict_size=16, num_bins=8)
