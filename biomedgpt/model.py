"""BiomedGPT encoder-decoder in plain PyTorch.

Everything a reader needs to understand the network is in this file:

  * ResNet          - first three stages of a torchvision ResNet (stride 16, 1024 channels) that turn an image
                      into (H/16 * W/16) "patch" vectors.
  * Attention       - multi-head attention as in BiomedGPT: q is scaled by 1/sqrt(2*head_dim), an additive
                      position bias (B, H, T, S) is added to the scores, and optional per-head output scaling.
  * Encoder         - [image patches ; text tokens] -> pre-LN Transformer. Positions enter through (a) a
                      q/k bias computed from learned absolute position embeddings and (b) per-layer bucketed
                      relative position tables (1-D for text, 2-D for the image grid).
  * Decoder         - pre-LN Transformer with cross-attention; the same two position mechanisms (self and cross);
                      can emit text, <bin_i> location tokens or <code_i> VQ image tokens (code_masks switches the
                      decoder to image position embeddings for a sample).
  * BiomedGPT       - the model, plus `generate()` (greedy / beam search with a KV cache, prefix tokens,
                      no-repeat-ngram blocking and token-level constraints), numerically equivalent to the
                      fairseq SequenceGenerator used by the original code.

Parameter names mirror the fairseq checkpoints so a converted checkpoint loads with `load_state_dict` directly.
The reference implementation is BiomedGPT/models/ofa/*.py; comments cite it as `unify_transformer.py:LINE`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

# ----------------------------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------------------------

RESNET_LAYERS = {"resnet50": (3, 4, 6), "resnet101": (3, 4, 23), "resnet152": (3, 8, 36)}


@dataclass
class BiomedGPTConfig:
    # vocabulary: 50264 GPT-2 BPE entries (fairseq order) + <mask> + 8192 <code_i> + 1000 <bin_i>
    vocab_size: int = 59457
    bos_token_id: int = 0
    pad_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    code_dict_size: int = 8192
    num_bins: int = 1000
    # transformer
    d_model: int = 256
    encoder_layers: int = 4
    decoder_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 1024
    activation: str = "gelu"
    dropout: float = 0.0
    attention_dropout: float = 0.0
    activation_dropout: float = 0.0
    encoder_drop_path_rate: float = 0.0
    decoder_drop_path_rate: float = 0.0
    max_source_positions: int = 1024
    max_target_positions: int = 1024
    # NormFormer extras (all BiomedGPT checkpoints were trained with --scale-attn --scale-fc --scale-heads)
    scale_attn: bool = True
    scale_fc: bool = True
    scale_heads: bool = True
    scale_resids: bool = False
    # embeddings
    scale_embedding: bool = False  # fairseq --no-scale-embedding is the BiomedGPT default
    layernorm_embedding: bool = True
    patch_layernorm_embedding: bool = True
    code_layernorm_embedding: bool = True
    add_type_embedding: bool = True
    entangle_position_embedding: bool = False  # add absolute positions to the inputs as well (off in BiomedGPT)
    # positions
    token_bucket_size: int = 256
    image_bucket_size: int = 42
    attn_scale_factor: float = 2.0
    code_image_size: int = 128  # VQ codes cover a code_image_size/8 grid (16x16 = 256 codes)
    orig_patch_image_size: int = 256  # grid the image position embeddings were trained on
    interpolate_position: bool = False  # bilinearly interpolate image position embeddings for larger inputs
    # vision
    resnet_type: str = "resnet50"
    resnet_drop_path_rate: float = 0.0
    freeze_resnet: bool = False  # FrozenBatchNorm2d instead of BatchNorm2d (checkpoint keys are identical)
    # implementation switches (numerically equivalent unless stated)
    attn_impl: str = "sdpa"  # "sdpa" or "eager" (the literal reference loop)
    gradient_checkpointing: bool = False

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> BiomedGPTConfig:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


# Presets from BiomedGPT/models/ofa/ofa.py:320-436. large/xlarge are the OFA-Large / OFA-Huge shapes that the 2025
# BiomedGPT-Large (472M) / -XLarge (930M) checkpoints were initialised from (arXiv 2505.17436).
CONFIGS: dict[str, dict] = {
    "tiny": dict(d_model=256, ffn_dim=1024, encoder_layers=4, decoder_layers=4, num_heads=4, resnet_type="resnet50"),
    "medium": dict(d_model=512, ffn_dim=2048, encoder_layers=4, decoder_layers=4, num_heads=8,
                   resnet_type="resnet101"),
    "base": dict(d_model=768, ffn_dim=3072, encoder_layers=6, decoder_layers=6, num_heads=12,
                 resnet_type="resnet101"),
    "large": dict(d_model=1024, ffn_dim=4096, encoder_layers=12, decoder_layers=12, num_heads=16,
                  resnet_type="resnet152"),
    "xlarge": dict(d_model=1280, ffn_dim=5120, encoder_layers=24, decoder_layers=12, num_heads=16,
                   resnet_type="resnet152"),
}


def get_config(name: str, **overrides) -> BiomedGPTConfig:
    return BiomedGPTConfig(**{**CONFIGS[name], **overrides})


# ----------------------------------------------------------------------------------------------------------------------
# Small building blocks
# ----------------------------------------------------------------------------------------------------------------------


def gelu(x: Tensor) -> Tensor:
    # fairseq's "gelu": exact erf GELU computed in fp32 (fairseq/modules/gelu.py)
    return F.gelu(x.float()).type_as(x)


ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {"gelu": gelu, "relu": F.relu}


def drop_path(x: Tensor, p: float, training: bool, batch_dim: int = 0) -> Tensor:
    """Stochastic depth: drop the whole residual branch for a random subset of samples."""
    if p == 0.0 or not training:
        return x
    shape = [1] * x.ndim
    shape[batch_dim] = x.shape[batch_dim]
    keep = torch.rand(shape, dtype=x.dtype, device=x.device).add_(1 - p).floor_()
    return x / (1 - p) * keep


class Embedding(nn.Embedding):
    """nn.Embedding with the fairseq init: N(0, d^-0.5), zero padding row, or all zeros for relative-position tables."""

    def __init__(self, num: int, dim: int, padding_idx: Optional[int] = None, zero_init: bool = False):
        super().__init__(num, dim, padding_idx=padding_idx)
        nn.init.normal_(self.weight, mean=0, std=dim**-0.5)
        if padding_idx is not None:
            nn.init.constant_(self.weight[padding_idx], 0)
        if zero_init:
            nn.init.constant_(self.weight, 0)


def make_token_bucket_position(bucket_size: int, max_position: int = 1024) -> Tensor:
    """Log-bucketed 1-D relative position index, (max_position, max_position). unify_transformer.py:53"""
    context_pos = torch.arange(max_position, dtype=torch.long)[:, None]
    memory_pos = torch.arange(max_position, dtype=torch.long)[None, :]
    relative_pos = context_pos - memory_pos
    sign = torch.sign(relative_pos)
    mid = bucket_size // 2
    abs_pos = torch.where((relative_pos < mid) & (relative_pos > -mid), mid - 1, torch.abs(relative_pos))
    log_pos = torch.ceil(torch.log(abs_pos / mid) / math.log((max_position - 1) / mid) * (mid - 1)) + mid
    log_pos = log_pos.int()
    bucket_pos = torch.where(abs_pos.le(mid), relative_pos, log_pos * sign).long()
    return bucket_pos + bucket_size - 1


def make_image_bucket_position(bucket_size: int, num_relative_distance: int) -> Tensor:
    """2-D relative position index over a bucket_size x bucket_size grid + one special cell. unify_transformer.py:66"""
    coords = torch.stack(torch.meshgrid([torch.arange(bucket_size), torch.arange(bucket_size)], indexing="ij"))
    coords_flatten = torch.flatten(coords, 1)  # 2, N
    relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, N, N
    relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # N, N, 2
    relative_coords[:, :, 0] += bucket_size - 1
    relative_coords[:, :, 1] += bucket_size - 1
    relative_coords[:, :, 0] *= 2 * bucket_size - 1
    index = torch.zeros(size=(bucket_size * bucket_size + 1,) * 2, dtype=relative_coords.dtype)
    index[1:, 1:] = relative_coords.sum(-1)
    index[0, 0:] = num_relative_distance - 3
    index[0:, 0] = num_relative_distance - 2
    index[0, 0] = num_relative_distance - 1
    return index


# ----------------------------------------------------------------------------------------------------------------------
# Vision: ResNet stages 1-3 (models/ofa/resnet.py)
# ----------------------------------------------------------------------------------------------------------------------


class FrozenBatchNorm2d(nn.Module):
    """BatchNorm2d with fixed statistics and affine parameters (buffers), used with --freeze-resnet."""

    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.ones(num_features))
        self.register_buffer("bias", torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features) - eps)

    def forward(self, x: Tensor) -> Tensor:
        return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, False, 0.0, self.eps)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        state_dict.pop(prefix + "num_batches_tracked", None)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None,
                 norm_layer: type = nn.BatchNorm2d, drop_path_rate: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = norm_layer(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn2 = norm_layer(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False)
        self.bn3 = norm_layer(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.drop_path_rate = drop_path_rate

    def forward(self, x: Tensor) -> Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        identity = x if self.downsample is None else self.downsample(x)
        return self.relu(identity + drop_path(out, self.drop_path_rate, self.training))


class ResNet(nn.Module):
    """conv1 -> layer1..3 of a ResNet-50/101/152. Input (B, 3, H, W) -> features (B, 1024, H/16, W/16)."""

    def __init__(self, layers: tuple[int, int, int], norm_layer: type = nn.BatchNorm2d, drop_path_rate: float = 0.0):
        super().__init__()
        self._norm_layer = norm_layer
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = norm_layer(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, layers[0], 1, drop_path_rate)
        self.layer2 = self._make_layer(128, layers[1], 2, drop_path_rate)
        self.layer3 = self._make_layer(256, layers[2], 2, drop_path_rate)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int, drop_path_rate: float) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(nn.Conv2d(self.inplanes, planes * 4, 1, stride=stride, bias=False),
                                       self._norm_layer(planes * 4))
        dpr = torch.linspace(0, drop_path_rate, blocks).tolist()
        layers = [Bottleneck(self.inplanes, planes, stride, downsample, self._norm_layer)]
        self.inplanes = planes * 4
        layers += [Bottleneck(self.inplanes, planes, norm_layer=self._norm_layer, drop_path_rate=dpr[i])
                   for i in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        return self.layer3(self.layer2(self.layer1(x)))


# ----------------------------------------------------------------------------------------------------------------------
# Attention and Transformer layers
# ----------------------------------------------------------------------------------------------------------------------


class Attention(nn.Module):
    """Multi-head attention with additive bias. Shapes: x (B, T, C); attn_bias (B, H, T, S) float, -inf = masked.

    Matches unify_multihead_attention.py: q *= (head_dim * scale_factor)^-0.5 ; scores += bias ; fp32 softmax ;
    optional per-head scale c_attn (--scale-heads) ; out_proj.
    """

    def __init__(self, cfg: BiomedGPTConfig, cross: bool = False):
        super().__init__()
        d, h = cfg.d_model, cfg.num_heads
        self.num_heads, self.head_dim, self.cross = h, d // h, cross
        self.scaling = float(self.head_dim * cfg.attn_scale_factor) ** -0.5
        self.dropout = cfg.attention_dropout
        self.attn_impl = cfg.attn_impl
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.q_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.c_attn = nn.Parameter(torch.ones(h)) if cfg.scale_heads else None
        for proj in (self.k_proj, self.v_proj, self.q_proj):
            nn.init.xavier_uniform_(proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.constant_(self.out_proj.bias, 0.0)

    def _split(self, x: Tensor) -> Tensor:  # (B, T, C) -> (B, H, T, D)
        return x.view(x.size(0), x.size(1), self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, kv: Optional[Tensor] = None, attn_bias: Optional[Tensor] = None,
                cache: Optional[LayerCache] = None) -> Tensor:
        """kv: source for keys/values (cross attention); None = self attention.
        cache: LayerCache-like object (see below) that accumulates self-attention keys/values across decoding steps and
        stores the cross-attention keys/values once."""
        q = self._split(self.q_proj(x))
        if self.cross:
            if cache is not None:
                k, v = cache.cross(lambda: (self._split(self.k_proj(kv)), self._split(self.v_proj(kv))))
            else:
                k, v = self._split(self.k_proj(kv)), self._split(self.v_proj(kv))
        else:
            k, v = self._split(self.k_proj(x)), self._split(self.v_proj(x))
            if cache is not None:
                k, v = cache.update_self(k, v)
        if self.attn_impl == "sdpa":
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, scale=self.scaling,
                                                 dropout_p=self.dropout if self.training else 0.0)
        else:  # eager: the literal reference computation
            scores = torch.matmul(q * self.scaling, k.transpose(-1, -2))
            if attn_bias is not None:
                scores = scores + attn_bias
            probs = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(scores)
            probs = F.dropout(probs, p=self.dropout, training=self.training)
            out = torch.matmul(probs, v)
        out = out.transpose(1, 2)  # (B, T, H, D)
        if self.c_attn is not None:
            out = out * self.c_attn[None, None, :, None]
        return self.out_proj(out.reshape(x.size(0), x.size(1), -1))


class LayerCache:
    """KV cache of one decoder layer: self-attention keys/values grow by concatenation, cross-attention keys/values
    are computed once. Any object with `update_self`, `cross` and `seq_len` works (biomedgpt/hf wraps the
    transformers Cache in the same protocol)."""

    def __init__(self):
        self.k = self.v = self.ck = self.cv = None

    @property
    def seq_len(self) -> int:
        return 0 if self.k is None else self.k.size(2)

    def update_self(self, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        if self.k is not None:
            k, v = torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)
        self.k, self.v = k, v
        return k, v

    def cross(self, compute: Callable[[], tuple[Tensor, Tensor]]) -> tuple[Tensor, Tensor]:
        if self.ck is None:
            self.ck, self.cv = compute()
        return self.ck, self.cv

    def reorder(self, idx: Tensor) -> None:
        for name in ("k", "v", "ck", "cv"):
            t = getattr(self, name)
            if t is not None:
                setattr(self, name, t.index_select(0, idx))


def _build_ffn(layer: nn.Module, cfg: BiomedGPTConfig) -> None:
    """fc1 -> act -> (ffn_layernorm) -> fc2, as direct attributes so parameter names equal the fairseq keys."""
    layer.fc1 = nn.Linear(cfg.d_model, cfg.ffn_dim)
    layer.fc2 = nn.Linear(cfg.ffn_dim, cfg.d_model)
    layer.ffn_layernorm = nn.LayerNorm(cfg.ffn_dim) if cfg.scale_fc else None
    layer.act = ACTIVATIONS[cfg.activation]
    layer.activation_dropout = cfg.activation_dropout


def _ffn(layer: nn.Module, x: Tensor) -> Tensor:
    x = F.dropout(layer.act(layer.fc1(x)), layer.activation_dropout, layer.training)
    if layer.ffn_layernorm is not None:
        x = layer.ffn_layernorm(x)
    return F.dropout(layer.fc2(x), layer.dropout, layer.training)


class EncoderLayer(nn.Module):
    """Pre-LN: x + Attn(LN(x)) ; x + FFN(LN(x)). unify_transformer_layer.py:110"""

    def __init__(self, cfg: BiomedGPTConfig, drop_path_rate: float = 0.0):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.attn_ln = nn.LayerNorm(cfg.d_model) if cfg.scale_attn else None
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.w_resid = nn.Parameter(torch.ones(cfg.d_model)) if cfg.scale_resids else None
        self.dropout, self.drop_path_rate = cfg.dropout, drop_path_rate
        _build_ffn(self, cfg)

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        h = self.self_attn(self.self_attn_layer_norm(x), attn_bias=attn_bias)
        if self.attn_ln is not None:
            h = self.attn_ln(h)
        x = x + drop_path(F.dropout(h, self.dropout, self.training), self.drop_path_rate, self.training)
        h = _ffn(self, self.final_layer_norm(x))
        if self.w_resid is not None:
            x = x * self.w_resid
        return x + drop_path(h, self.drop_path_rate, self.training)


class DecoderLayer(nn.Module):
    """Pre-LN: self-attention, cross-attention, FFN. unify_transformer_layer.py:295"""

    def __init__(self, cfg: BiomedGPTConfig, drop_path_rate: float = 0.0):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.self_attn_ln = nn.LayerNorm(cfg.d_model) if cfg.scale_attn else None
        self.encoder_attn = Attention(cfg, cross=True)
        self.encoder_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.cross_attn_ln = nn.LayerNorm(cfg.d_model) if cfg.scale_attn else None
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.w_resid = nn.Parameter(torch.ones(cfg.d_model)) if cfg.scale_resids else None
        self.dropout, self.drop_path_rate = cfg.dropout, drop_path_rate
        _build_ffn(self, cfg)

    def _residual(self, x: Tensor, h: Tensor) -> Tensor:
        return x + drop_path(F.dropout(h, self.dropout, self.training), self.drop_path_rate, self.training)

    def forward(self, x: Tensor, enc: Tensor, self_bias: Tensor, cross_bias: Tensor,
                cache: Optional[LayerCache] = None) -> Tensor:
        h = self.self_attn(self.self_attn_layer_norm(x), attn_bias=self_bias, cache=cache)
        if self.self_attn_ln is not None:
            h = self.self_attn_ln(h)
        x = self._residual(x, h)
        h = self.encoder_attn(self.encoder_attn_layer_norm(x), kv=enc, attn_bias=cross_bias, cache=cache)
        if self.cross_attn_ln is not None:
            h = self.cross_attn_ln(h)
        x = self._residual(x, h)
        h = _ffn(self, self.final_layer_norm(x))
        if self.w_resid is not None:
            x = x * self.w_resid
        return x + drop_path(h, self.drop_path_rate, self.training)


# ----------------------------------------------------------------------------------------------------------------------
# Encoder
# ----------------------------------------------------------------------------------------------------------------------


@dataclass
class EncoderOutput:
    hidden: Tensor  # (B, S, C) final encoder states
    padding_mask: Tensor  # (B, S) bool, True = padding
    pos_embed: Tensor  # (B, S, C) layer-normed absolute position embeddings (keys for the decoder's cross bias)

    def index_select(self, idx: Tensor) -> EncoderOutput:
        return EncoderOutput(self.hidden[idx], self.padding_mask[idx], self.pos_embed[idx])


class Encoder(nn.Module):
    def __init__(self, cfg: BiomedGPTConfig, embed_tokens: nn.Embedding):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d_model, cfg.num_heads
        self.padding_idx = cfg.pad_token_id
        self.embed_tokens = embed_tokens
        self.embed_scale = math.sqrt(d) if cfg.scale_embedding else 1.0
        self.layernorm_embedding = nn.LayerNorm(d) if cfg.layernorm_embedding else None
        self.type_embedding = Embedding(2, d) if cfg.add_type_embedding else None
        norm_layer = FrozenBatchNorm2d if cfg.freeze_resnet else nn.BatchNorm2d
        self.embed_images = ResNet(RESNET_LAYERS[cfg.resnet_type], norm_layer, cfg.resnet_drop_path_rate)
        self.image_proj = nn.Linear(1024, d)
        nn.init.xavier_uniform_(self.image_proj.weight)
        nn.init.constant_(self.image_proj.bias, 0.0)
        self.patch_layernorm_embedding = nn.LayerNorm(d) if cfg.patch_layernorm_embedding else None
        self.embed_positions = Embedding(cfg.max_source_positions + 2, d)
        self.embed_image_positions = Embedding(cfg.image_bucket_size**2 + 1, d)
        self.pos_ln = nn.LayerNorm(d)
        self.image_pos_ln = nn.LayerNorm(d)
        self.pos_scaling = float(d / h * cfg.attn_scale_factor) ** -0.5
        self.pos_q_linear = nn.Linear(d, d)
        self.pos_k_linear = nn.Linear(d, d)
        dpr = torch.linspace(0, cfg.encoder_drop_path_rate, cfg.encoder_layers).tolist()
        self.layers = nn.ModuleList([EncoderLayer(cfg, dpr[i]) for i in range(cfg.encoder_layers)])
        self.layer_norm = nn.LayerNorm(d)
        token_num_rel_dis = 2 * cfg.token_bucket_size - 1
        image_num_rel_dis = (2 * cfg.image_bucket_size - 1) ** 2 + 3
        self.token_rel_pos_table_list = nn.ModuleList(
            [Embedding(token_num_rel_dis, h, zero_init=True) for _ in range(cfg.encoder_layers)])
        self.image_rel_pos_table_list = nn.ModuleList(
            [Embedding(image_num_rel_dis, h, zero_init=True) for _ in range(cfg.encoder_layers)])
        self._buckets: dict = {}  # relative-position index tables, built lazily per device (see rp_buckets)

    def rp_buckets(self, device) -> tuple[Tensor, Tensor]:
        """(token_rp_bucket (1024, 1024), image_rp_bucket (B²+1, B²+1)); computed on first use so that models built on
        the meta device (transformers from_pretrained) get correct tables."""
        if device not in self._buckets:
            cfg = self.cfg
            n = (2 * cfg.image_bucket_size - 1) ** 2 + 3
            self._buckets[device] = (make_token_bucket_position(cfg.token_bucket_size).to(device),
                                     make_image_bucket_position(cfg.image_bucket_size, n).to(device))
        return self._buckets[device]

    # -- position helpers -------------------------------------------------------------------------------------------
    def text_rel_bias(self, seq_len: int, idx: int) -> Tensor:  # (1, H, T, T)
        rp_bucket = self.rp_buckets(self.embed_tokens.weight.device)[0][:seq_len, :seq_len]
        return F.embedding(rp_bucket, self.token_rel_pos_table_list[idx].weight).permute(2, 0, 1).unsqueeze(0)

    def image_rel_bias(self, image_position_ids: Tensor, idx: int) -> Tensor:  # (B, H, N, N)
        image_rp_bucket = self.rp_buckets(image_position_ids.device)[1]
        rp_bucket = image_rp_bucket[image_position_ids[:, :, None], image_position_ids[:, None, :]]
        return F.embedding(rp_bucket, self.image_rel_pos_table_list[idx].weight).permute(0, 3, 1, 2)

    def embed_image(self, patch_images: Tensor, sample_patch_num: Optional[int] = None):
        """ResNet -> (B, N, 1024) patch features, (B, N) position ids, (B, N, C) position embeddings.
        unify_transformer.py:651"""
        feats = self.embed_images(patch_images)  # (B, 1024, h, w)
        bsz, _, h, w = feats.shape
        feats = feats.flatten(2).transpose(1, 2)  # (B, N, 1024)
        pos_idx = (torch.arange(w, device=feats.device)[None, :] + torch.arange(h, device=feats.device)[:, None]
                   * self.cfg.image_bucket_size + 1).view(-1)
        pos_ids = pos_idx[None, :].expand(bsz, -1)
        if sample_patch_num is not None:  # training-time random subset of patches
            order = torch.stack([torch.randperm(h * w, device=feats.device)[:sample_patch_num] for _ in range(bsz)])
            feats = feats.gather(1, order.unsqueeze(2).expand(-1, -1, feats.size(2)))
            pos_ids = pos_ids.gather(1, order)
        orig_hw = self.cfg.orig_patch_image_size // 16
        if self.cfg.interpolate_position and h * w > orig_hw**2:
            old_ids = (torch.arange(orig_hw, device=feats.device)[None, :] + torch.arange(orig_hw, device=feats.device)
                       [:, None] * self.cfg.image_bucket_size + 1)
            old = self.embed_image_positions(old_ids).reshape(1, orig_hw, orig_hw, -1).permute(0, 3, 1, 2)
            pos_embed = F.interpolate(old, size=(h, w), mode="bilinear").permute(0, 2, 3, 1).reshape(1, h * w, -1)
            pos_embed = pos_embed.expand(bsz, -1, -1)
        else:
            pos_embed = self.embed_image_positions(pos_ids)
        return feats, pos_ids, pos_embed

    # -- forward ------------------------------------------------------------------------------------------------------
    def forward(self, src_tokens: Tensor, patch_images: Optional[Tensor] = None, patch_masks: Optional[Tensor] = None,
                patch_images_2: Optional[Tensor] = None, sample_patch_num: Optional[int] = None,
                token_embeddings: Optional[Tensor] = None) -> EncoderOutput:
        """src_tokens (B, T) ; patch_images (B, 3, H, W) ; patch_masks (B,) bool, False = this sample has no image.
        patch_images_2: optional second image (type embedding 2 is not available with a 2-row table; OFA requires
        add_type_embedding and uses index 2 only in its own 3-row variant - here it is embedded like image 1)."""
        bsz, tlen = src_tokens.shape
        pad_mask = src_tokens.eq(self.padding_idx)  # (B, T)
        pos_embed = self.embed_positions(torch.arange(tlen, device=src_tokens.device))[None].expand(bsz, -1, -1)

        # text embeddings (unify_transformer.py:704)
        x = self.embed_tokens(src_tokens) if token_embeddings is None else token_embeddings
        x = self.embed_scale * x
        if self.cfg.entangle_position_embedding:
            x = x + pos_embed
        if self.type_embedding is not None:
            x = x + self.type_embedding(torch.zeros_like(src_tokens))
        if self.layernorm_embedding is not None:
            x = self.layernorm_embedding(x)
        x = F.dropout(x, self.cfg.dropout, self.training)
        pieces, pads, pos_pieces, image_blocks = [x], [pad_mask], [self.pos_ln(pos_embed)], []

        for images, type_id in ((patch_images, 1), (patch_images_2, 2)):  # images are prepended: [img2, img1, text]
            if images is None:
                continue
            feats, img_pos_ids, img_pos = self.embed_image(images, sample_patch_num)
            img_pad = torch.zeros(feats.shape[:2], dtype=torch.bool, device=feats.device)
            if patch_masks is not None:
                img_pad[~patch_masks] = True
            ix = self.embed_scale * self.image_proj(feats)
            if self.cfg.entangle_position_embedding:
                ix = ix + img_pos
            if self.type_embedding is not None:
                ix = ix + self.type_embedding(torch.full(feats.shape[:2], min(type_id, 1), device=feats.device))
            if self.patch_layernorm_embedding is not None:
                ix = self.patch_layernorm_embedding(ix)
            ix = F.dropout(ix, self.cfg.dropout, self.training)
            pieces.insert(0, ix)
            pads.insert(0, img_pad)
            pos_pieces.insert(0, self.image_pos_ln(img_pos))
            image_blocks.insert(0, img_pos_ids)

        x, padding_mask, pos_embed = torch.cat(pieces, 1), torch.cat(pads, 1), torch.cat(pos_pieces, 1)
        x = x * (1 - padding_mask.unsqueeze(-1).type_as(x))  # zero out padded positions (unify_transformer.py:871)

        # absolute position bias from q/k projections of the position embeddings (unify_transformer.py:884)
        h = self.cfg.num_heads
        pos_q = self.pos_q_linear(pos_embed).view(bsz, -1, h, self.cfg.head_dim).transpose(1, 2) * self.pos_scaling
        pos_k = self.pos_k_linear(pos_embed).view(bsz, -1, h, self.cfg.head_dim).transpose(1, 2)
        abs_pos_bias = torch.matmul(pos_q, pos_k.transpose(2, 3))  # (B, H, S, S)
        key_mask = torch.zeros_like(abs_pos_bias[:, :1, :1, :]).masked_fill(padding_mask[:, None, None, :],
                                                                            float("-inf"))

        for idx, layer in enumerate(self.layers):
            bias = abs_pos_bias.clone()
            bias[:, :, -tlen:, -tlen:] += self.text_rel_bias(tlen, idx)
            start = 0
            for img_pos_ids in image_blocks:
                n = img_pos_ids.size(1)
                bias[:, :, start:start + n, start:start + n] += self.image_rel_bias(img_pos_ids, idx)
                start += n
            bias = bias + key_mask
            if self.cfg.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, bias, use_reentrant=False)
            else:
                x = layer(x, bias)
        return EncoderOutput(self.layer_norm(x), padding_mask, pos_embed)


# ----------------------------------------------------------------------------------------------------------------------
# Decoder
# ----------------------------------------------------------------------------------------------------------------------


class Decoder(nn.Module):
    def __init__(self, cfg: BiomedGPTConfig, embed_tokens: nn.Embedding):
        super().__init__()
        self.cfg = cfg
        d, h = cfg.d_model, cfg.num_heads
        self.padding_idx = cfg.pad_token_id
        self.embed_tokens = embed_tokens
        self.embed_scale = math.sqrt(d) if cfg.scale_embedding else 1.0
        self.layernorm_embedding = nn.LayerNorm(d) if cfg.layernorm_embedding else None
        self.code_layernorm_embedding = nn.LayerNorm(d) if cfg.code_layernorm_embedding else None
        self.embed_positions = Embedding(cfg.max_target_positions + 2, d)
        self.embed_image_positions = Embedding(cfg.image_bucket_size**2 + 1, d)
        self.pos_ln = nn.LayerNorm(d)
        self.image_pos_ln = nn.LayerNorm(d)
        self.pos_scaling = float(d / h * cfg.attn_scale_factor) ** -0.5
        self.self_pos_q_linear = nn.Linear(d, d)
        self.self_pos_k_linear = nn.Linear(d, d)
        self.cross_pos_q_linear = nn.Linear(d, d)
        self.cross_pos_k_linear = nn.Linear(d, d)
        dpr = torch.linspace(0, cfg.decoder_drop_path_rate, cfg.decoder_layers).tolist()
        self.layers = nn.ModuleList([DecoderLayer(cfg, dpr[i]) for i in range(cfg.decoder_layers)])
        self.layer_norm = nn.LayerNorm(d)
        self.output_projection = nn.Linear(d, cfg.vocab_size, bias=False)
        self.output_projection.weight = embed_tokens.weight  # --share-all-embeddings
        token_num_rel_dis = 2 * cfg.token_bucket_size - 1
        image_num_rel_dis = (2 * cfg.image_bucket_size - 1) ** 2 + 3
        self.token_rel_pos_table_list = nn.ModuleList(
            [Embedding(token_num_rel_dis, h, zero_init=True) for _ in range(cfg.decoder_layers)])
        self.image_rel_pos_table_list = nn.ModuleList(
            [Embedding(image_num_rel_dis, h, zero_init=True) for _ in range(cfg.decoder_layers)])
        self._buckets: dict = {}

    def rp_buckets(self, device) -> tuple[Tensor, Tensor, Tensor]:
        """(token_rp_bucket, image_rp_bucket, image_position_idx) built lazily per device. image_position_idx are the
        decoder positions of <code_i> targets: 0 for bos, the code grid, then fillers (unify_transformer.py:1193)."""
        if device not in self._buckets:
            cfg = self.cfg
            n = (2 * cfg.image_bucket_size - 1) ** 2 + 3
            window = cfg.code_image_size // 8
            grid = (torch.arange(window)[None, :] + torch.arange(window)[:, None] * cfg.image_bucket_size + 1).view(-1)
            filler = min(1024, cfg.image_bucket_size**2)  # 1024 in models/ofa (bucket 42); clamped for tiny configs
            idx = torch.cat([torch.tensor([0]), grid, torch.full((769,), filler)])
            self._buckets[device] = (make_token_bucket_position(cfg.token_bucket_size).to(device),
                                     make_image_bucket_position(cfg.image_bucket_size, n).to(device), idx.to(device))
        return self._buckets[device]

    @property
    def image_position_idx(self) -> Tensor:
        return self.rp_buckets(self.embed_tokens.weight.device)[2]

    def pos_bias(self, tgt_pos: Tensor, key_pos: Tensor, use_image: bool, self_attn: bool = False) -> Tensor:
        """(B, H, T, S) bias from position embeddings. Self attention: queries `tgt_pos`, keys `key_pos` (both target
        positions, through self_pos_q/k_linear); cross attention: keys are the encoder's position embeddings
        (unify_transformer.py:1288)."""
        bsz, h, hd = tgt_pos.size(0), self.cfg.num_heads, self.cfg.head_dim
        norm = self.image_pos_ln if use_image else self.pos_ln
        if self_attn:
            q = self.self_pos_q_linear(norm(tgt_pos)).view(bsz, -1, h, hd).transpose(1, 2) * self.pos_scaling
            k = self.self_pos_k_linear(norm(key_pos)).view(bsz, -1, h, hd).transpose(1, 2)
        else:
            q = self.cross_pos_q_linear(norm(tgt_pos)).view(bsz, -1, h, hd).transpose(1, 2) * self.pos_scaling
            k = self.cross_pos_k_linear(key_pos).view(bsz, -1, h, hd).transpose(1, 2)
        return torch.matmul(q, k.transpose(2, 3))

    def rel_bias(self, seq_len: int, idx: int, use_image: bool, positions: Optional[Tensor] = None) -> Tensor:
        """(1, H, T, T) relative-position bias for positions 0..T-1, or (B, H, T, T) for explicit `positions` (B, T)
        (left-padded decoder prompts, see forward)."""
        token_rp, image_rp, image_idx = self.rp_buckets(self.embed_tokens.weight.device)
        if positions is None:
            positions = torch.arange(seq_len, device=token_rp.device)[None]
        if use_image:
            ids = image_idx[positions]  # (B, T)
            rp_bucket = image_rp[ids[:, :, None], ids[:, None, :]]
            table = self.image_rel_pos_table_list[idx].weight
        else:
            rp_bucket = token_rp[positions[:, :, None], positions[:, None, :]]
            table = self.token_rel_pos_table_list[idx].weight
        return F.embedding(rp_bucket, table).permute(0, 3, 1, 2)  # (B or 1, H, T, T)

    def forward(self, prev_output_tokens: Tensor, enc: EncoderOutput, code_masks: Optional[Tensor] = None,
                cache: Optional[list] = None, features_only: bool = False, tokens_are_new: bool = False,
                padding_mask: Optional[Tensor] = None) -> Tensor:
        """prev_output_tokens (B, T): the full target prefix starting with bos. code_masks (B,) bool: sample emits VQ
        codes. cache: list of LayerCache (one per layer); the first `cache[0].seq_len` tokens are already cached and
        only the remaining ones are computed (incremental decoding). With tokens_are_new=True the tensor holds only
        the not-yet-cached tokens (transformers' generate slices them this way). padding_mask (B, T) bool, True =
        pad, for ALL T positions (default: prev_output_tokens == pad; required with tokens_are_new when the cached
        prompt had pads). Pads are masked as keys; LEFT-padded prompts (transformers' batched generate with ragged
        decoder prompts) get contiguous positions 0, 1, ... from the mask, so the result equals the unpadded sample.
        Right-padded / unpadded inputs are computed exactly as the original. Returns logits (B, T_new, V)."""
        past = cache[0].seq_len if cache is not None else 0
        if tokens_are_new and cache is not None:
            prev_output_tokens = torch.cat([prev_output_tokens.new_full((prev_output_tokens.size(0), past),
                                                                        self.padding_idx + 2), prev_output_tokens], 1)
        bsz, total = prev_output_tokens.shape
        if padding_mask is None:
            padding_mask = prev_output_tokens.eq(self.padding_idx)
        use_code = code_masks is not None and bool(code_masks.any())
        # positions: arange (the original) unless a row starts with pad (left padding), then the pad-free count
        arange = torch.arange(total, device=prev_output_tokens.device)
        positions = None
        if bool(padding_mask[:, 0].any()):
            positions = torch.where(padding_mask, arange[None], (~padding_mask).long().cumsum(1) - 1).clamp_min(0)
        pos_ids = arange[None].expand(bsz, -1) if positions is None else positions
        pos_all = self.embed_positions(pos_ids)
        if use_code:
            img_pos = self.embed_image_positions(self.image_position_idx[pos_ids])
            pos_all = torch.where(code_masks[:, None, None], img_pos, pos_all)
        pos_new = pos_all[:, past:]

        self_bias = self.pos_bias(pos_new, pos_all, False, self_attn=True)  # (B, H, T_new, total)
        cross_bias = self.pos_bias(pos_new, enc.pos_embed, False)  # (B, H, T_new, S)
        if use_code:
            cm = code_masks[:, None, None, None]
            self_bias = torch.where(cm, self.pos_bias(pos_new, pos_all, True, self_attn=True), self_bias)
            cross_bias = torch.where(cm, self.pos_bias(pos_new, enc.pos_embed, True), cross_bias)
        cross_bias = cross_bias + torch.zeros_like(cross_bias[:, :1, :1, :]).masked_fill(
            enc.padding_mask[:, None, None, :], float("-inf"))
        causal = torch.full((total, total), float("-inf"), device=pos_all.device).triu(1)[past:]
        self_bias = self_bias + causal
        if bool(padding_mask.any()):
            self_bias = self_bias.masked_fill(padding_mask[:, None, None, :], float("-inf"))
            if positions is not None:  # left pads attend to nothing: give those (ignored) rows a finite bias
                self_bias = self_bias.masked_fill(torch.isinf(self_bias).all(-1, keepdim=True), 0.0)

        rel_text = [self.rel_bias(total, i, False, positions)[:, :, past:] for i in range(len(self.layers))]
        rel_code = [self.rel_bias(total, i, True, positions)[:, :, past:] for i in range(len(self.layers))] \
            if use_code else None

        x = self.embed_scale * self.embed_tokens(prev_output_tokens[:, past:])
        if self.cfg.entangle_position_embedding:
            x = x + pos_new
        if self.layernorm_embedding is not None:
            if use_code and self.code_layernorm_embedding is not None:
                x = torch.where(code_masks[:, None, None], self.code_layernorm_embedding(x),
                                self.layernorm_embedding(x))
            else:
                x = self.layernorm_embedding(x)
        x = F.dropout(x, self.cfg.dropout, self.training)

        for idx, layer in enumerate(self.layers):
            bias = self_bias + rel_text[idx]
            if use_code:
                bias = torch.where(code_masks[:, None, None, None], self_bias + rel_code[idx], bias)
            layer_cache = None if cache is None else cache[idx]
            if self.cfg.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, enc.hidden, bias, cross_bias, use_reentrant=False)
            else:
                x = layer(x, enc.hidden, bias, cross_bias, layer_cache)
        x = self.layer_norm(x)
        return x if features_only else self.output_projection(x)


# ----------------------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------------------


class BiomedGPT(nn.Module):
    def __init__(self, cfg: BiomedGPTConfig):
        super().__init__()
        self.cfg = cfg
        embed_tokens = Embedding(cfg.vocab_size, cfg.d_model, cfg.pad_token_id)
        self.encoder = Encoder(cfg, embed_tokens)
        self.decoder = Decoder(cfg, embed_tokens)
        self.apply(self._init_bert_params)  # OFAModel.__init__: BERT-style init after construction (ofa.py:33)

    @staticmethod
    def _init_bert_params(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    # -- embeddings (BiomedGPT as an embedding model; MedImageInsight arXiv 2410.06542 used it this way) ---------------
    def encode_for_embedding(self, src_tokens: Tensor, patch_images: Optional[Tensor] = None,
                             patch_masks: Optional[Tensor] = None) -> tuple[Tensor, Tensor, Tensor]:
        """Final encoder states (after the last LayerNorm) with masks: returns (hidden (B, S, C), is_image (S,) bool,
        valid (B, S) bool). Image patch tokens come first in S, then the text tokens (unify_transformer.py:748)."""
        enc = self.encoder(src_tokens, patch_images, patch_masks)
        n_img = enc.hidden.size(1) - src_tokens.size(1)
        is_image = torch.zeros(enc.hidden.size(1), dtype=torch.bool, device=enc.hidden.device)
        is_image[:n_img] = True
        return enc.hidden, is_image, ~enc.padding_mask

    @staticmethod
    def _pool(hidden: Tensor, mask: Tensor, pooling: str) -> Tensor:
        """hidden (B, S, C), mask (B, S) bool -> (B, C). pooling: mean | max | last (last valid token)."""
        if pooling == "mean":
            m = mask.unsqueeze(-1).type_as(hidden)
            return (hidden * m).sum(1) / m.sum(1).clamp_min(1.0)
        if pooling == "max":
            return hidden.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values
        if pooling == "last":
            idx = mask.long().cumsum(1).argmax(1)  # position of the last valid token
            return hidden[torch.arange(hidden.size(0), device=hidden.device), idx]
        raise ValueError(f"unknown pooling {pooling!r}")

    def get_image_embedding(self, patch_images: Tensor, patch_masks: Optional[Tensor] = None, pooling: str = "mean",
                            normalize: bool = True, prompt_tokens: Optional[Tensor] = None) -> Tensor:
        """(B, 3, S, S) -> (B, C) image embedding = final encoder output averaged over the image patch tokens (the
        stride-16 ResNet grid, 256-900 tokens), L2-normalised. The encoder always runs on [image patches ; text], so
        a text source is needed: the default is the empty prompt [bos, eos]; pass `prompt_tokens` (B, T) to condition
        on a prompt instead (e.g. ' what does the image describe?'). MedImageInsight does not state how BiomedGPT
        embeddings were taken; this (last encoder layer, mean over image tokens) is our documented default."""
        bsz = patch_images.size(0)
        if prompt_tokens is None:
            prompt_tokens = torch.tensor([[self.cfg.bos_token_id, self.cfg.eos_token_id]] * bsz,
                                         device=patch_images.device)
        if patch_masks is None:
            patch_masks = torch.ones(bsz, dtype=torch.bool, device=patch_images.device)
        hidden, is_image, valid = self.encode_for_embedding(prompt_tokens, patch_images, patch_masks)
        emb = self._pool(hidden, valid & is_image[None, :], pooling)
        return F.normalize(emb, dim=-1) if normalize else emb

    def get_text_embedding(self, src_tokens: Tensor, pooling: str = "mean", normalize: bool = True) -> Tensor:
        """(B, T) source ids ([bos] ... [eos], pad = 1) -> (B, C): final encoder output averaged over the non-pad
        text tokens (no image), L2-normalised. Lives in the same space as get_image_embedding."""
        hidden, _, valid = self.encode_for_embedding(src_tokens)
        emb = self._pool(hidden, valid, pooling)
        return F.normalize(emb, dim=-1) if normalize else emb

    # -- checkpoint I/O (config.json + model.safetensors; tied weights stored once) ------------------------------------
    def save_pretrained(self, path: str, extra_config: Optional[dict] = None) -> None:
        import json
        import os

        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        cfg = {"model_type": "biomedgpt", **self.cfg.to_dict(), **(extra_config or {})}
        json.dump(cfg, open(os.path.join(path, "config.json"), "w"), indent=2)
        sd = {k: v.contiguous() for k, v in self.state_dict().items() if not k.startswith("decoder.embed_tokens.")
              and not k.startswith("decoder.output_projection.")}
        save_file(sd, os.path.join(path, "model.safetensors"), metadata={"format": "pt"})

    @classmethod
    def from_pretrained(cls, path: str, strict: bool = True, **overrides) -> BiomedGPT:
        import json
        import os

        from safetensors.torch import load_file

        cfg = BiomedGPTConfig.from_dict({**json.load(open(os.path.join(path, "config.json"))), **overrides})
        model = cls(cfg)
        sd = load_file(os.path.join(path, "model.safetensors"))
        model.load_state_dict(sd, strict=strict)  # decoder.embed_tokens / output_projection are tied to the encoder
        return model

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        sd = dict(state_dict)
        for k in ("decoder.embed_tokens.weight", "decoder.output_projection.weight"):
            sd.setdefault(k, sd["encoder.embed_tokens.weight"])
        return super().load_state_dict(sd, strict=strict, assign=assign)

    def num_parameters(self, trainable_only: bool = False) -> int:
        ps = {p.data_ptr(): p for p in self.parameters() if p.requires_grad or not trainable_only}
        return sum(p.numel() for p in ps.values())

    def forward(self, src_tokens: Tensor, prev_output_tokens: Tensor, patch_images: Optional[Tensor] = None,
                patch_masks: Optional[Tensor] = None, patch_images_2: Optional[Tensor] = None,
                code_masks: Optional[Tensor] = None, sample_patch_num: Optional[int] = None) -> Tensor:
        """Teacher-forced forward. Returns logits (B, T, V)."""
        enc = self.encoder(src_tokens, patch_images, patch_masks, patch_images_2, sample_patch_num)
        return self.decoder(prev_output_tokens, enc, code_masks)

    def new_cache(self) -> list[LayerCache]:
        return [LayerCache() for _ in self.decoder.layers]

    @staticmethod
    def reorder_cache(cache: list, idx: Tensor) -> None:
        for layer in cache:
            layer.reorder(idx)


# Beam search lives in generate.py to keep this file about the network; attach it as methods.
from . import generate as _gen  # noqa: E402

BiomedGPT.generate = _gen.generate
BiomedGPT._apply_constraints = _gen._apply_constraints
BiomedGPT._prefix_step = _gen._prefix_step
BiomedGPT._finalize = _gen._finalize
