"""Build the ORIGINAL fairseq BiomedGPT model of this repository (models/ofa) from a biomedgpt.model config, with the
fairseq shim in tests/fairseq_shim, for numerical comparison with the fairseq-free implementation."""
import argparse
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "fairseq_shim"))  # `fairseq` resolves to the shim first

import fairseq.data.data_utils as _shim_data_utils  # noqa: E402

# models/sequence_generator.py does `from data import data_utils`; the repository's data/data_utils.py needs the full
# fairseq (file_io), so hand it the shim's copy of the two helpers it uses.
_data_pkg = sys.modules.get("data") or types.ModuleType("data")
_data_pkg.data_utils = _shim_data_utils
sys.modules.setdefault("data", _data_pkg)
sys.modules["data.data_utils"] = _shim_data_utils

from models.ofa import ofa as ref_ofa  # noqa: E402
from models.sequence_generator import SequenceGenerator  # noqa: E402
from utils.trie import Trie  # noqa: E402,F401  (re-exported for the tests)


class FakeDictionary:
    """Just enough of fairseq.data.Dictionary for OFAModel.build_model / SequenceGenerator."""

    def __init__(self, size, bos=0, pad=1, eos=2, unk=3):
        self.size, self._bos, self._pad, self._eos, self._unk = size, bos, pad, eos, unk

    def __len__(self):
        return self.size

    def __contains__(self, sym):
        return sym == "<mask>"

    def bos(self):
        return self._bos

    def pad(self):
        return self._pad

    def eos(self):
        return self._eos

    def unk(self):
        return self._unk


class FakeTask:
    def __init__(self, d):
        self.source_dictionary = self.target_dictionary = d


def reference_args(cfg, patch_image_size=256):
    """argparse.Namespace equivalent to the CLI flags of the BiomedGPT scripts for a given biomedgpt.model config."""
    a = argparse.Namespace(
        encoder_embed_dim=cfg.d_model, encoder_ffn_embed_dim=cfg.ffn_dim, encoder_layers=cfg.encoder_layers,
        encoder_attention_heads=cfg.num_heads, decoder_layers=cfg.decoder_layers,
        decoder_attention_heads=cfg.num_heads, resnet_type=cfg.resnet_type, dropout=cfg.dropout,
        attention_dropout=cfg.attention_dropout, activation_dropout=cfg.activation_dropout,
        encoder_drop_path_rate=cfg.encoder_drop_path_rate, decoder_drop_path_rate=cfg.decoder_drop_path_rate,
        resnet_drop_path_rate=cfg.resnet_drop_path_rate, scale_attn=cfg.scale_attn, scale_fc=cfg.scale_fc,
        scale_heads=cfg.scale_heads, scale_resids=cfg.scale_resids, disable_entangle=True,
        entangle_position_embedding=cfg.entangle_position_embedding, add_type_embedding=cfg.add_type_embedding,
        layernorm_embedding=cfg.layernorm_embedding, patch_layernorm_embedding=cfg.patch_layernorm_embedding,
        code_layernorm_embedding=cfg.code_layernorm_embedding, no_scale_embedding=not cfg.scale_embedding,
        token_bucket_size=cfg.token_bucket_size, image_bucket_size=cfg.image_bucket_size,
        attn_scale_factor=cfg.attn_scale_factor, code_image_size=cfg.code_image_size,
        orig_patch_image_size=cfg.orig_patch_image_size, interpolate_position=cfg.interpolate_position,
        patch_image_size=patch_image_size, freeze_resnet=cfg.freeze_resnet, activation_fn=cfg.activation,
        max_source_positions=cfg.max_source_positions, max_target_positions=cfg.max_target_positions,
        encoder_normalize_before=True, decoder_normalize_before=True, share_all_embeddings=True,
        share_decoder_input_output_embed=True, encoder_learned_pos=True, decoder_learned_pos=True,
        adaptive_softmax_cutoff=None, adaptive_softmax_dropout=0, adaptive_softmax_factor=4, tie_adaptive_proj=False,
        encoder_layers_to_keep=None, decoder_layers_to_keep=None, encoder_layerdrop=0, decoder_layerdrop=0,
        quant_noise_pq=0, quant_noise_pq_block_size=8, quant_noise_scalar=0, adaptive_input=False,
        no_cross_attention=False, cross_self_attention=False, checkpoint_activations=False, offload_activations=False,
        tie_adaptive_weights=False, encoder_embed_path=None, decoder_embed_path=None, freeze_encoder_embedding=False,
        freeze_decoder_embedding=False, encoder_prompt=False, decoder_prompt=False, adapter=False, sync_bn=False,
        resnet_model_path=None, pooler_dropout=0.0, pooler_classifier="mlp", pooler_activation_fn="tanh",
        spectral_norm_classification_head=False, base_layers=0, relu_dropout=0.0, min_params_to_wrap=int(1e8),
    )
    ref_ofa.ofa_large_architecture(a)  # fill the remaining defaults exactly like the registered arch functions
    return a


def build_reference(cfg, patch_image_size=256):
    args = reference_args(cfg, patch_image_size)
    task = FakeTask(FakeDictionary(cfg.vocab_size, cfg.bos_token_id, cfg.pad_token_id, cfg.eos_token_id,
                                   cfg.unk_token_id))
    model = ref_ofa.OFAModel.build_model(args, task)
    model.eval()
    return model


def load_weights_into_reference(ref, model):
    """Copy a biomedgpt.model.BiomedGPT's weights into the reference model (same key names)."""
    sd = {k: v for k, v in model.state_dict().items()}
    sd["decoder.embed_tokens.weight"] = sd["encoder.embed_tokens.weight"]
    sd["decoder.output_projection.weight"] = sd["encoder.embed_tokens.weight"]
    missing, unexpected = ref.load_state_dict(sd, strict=False)
    allowed = {"encoder.version", "decoder.version", "encoder.token_rp_bucket", "encoder.image_rp_bucket",
               "decoder.token_rp_bucket", "decoder.image_rp_bucket", "decoder.image_position_idx"}
    assert set(missing) <= allowed, missing
    assert not unexpected, unexpected
    return ref


def reference_generator(ref, cfg, beam_size=1, max_len_b=20, min_len=1, len_penalty=1.0, normalize_scores=True,
                        no_repeat_ngram_size=0, temperature=1.0, constraint_trie=None, constraint_range=None,
                        gen_code=False, zero_shot=False):
    tgt_dict = FakeDictionary(cfg.vocab_size, cfg.bos_token_id, cfg.pad_token_id, cfg.eos_token_id, cfg.unk_token_id)
    return SequenceGenerator([ref], tgt_dict, beam_size=beam_size, max_len_b=max_len_b, min_len=min_len,
                             normalize_scores=normalize_scores, len_penalty=len_penalty,
                             no_repeat_ngram_size=no_repeat_ngram_size, temperature=temperature,
                             constraint_trie=constraint_trie, constraint_range=constraint_range, gen_code=gen_code,
                             zero_shot=zero_shot)
