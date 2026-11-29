import torch
import torch.nn.functional as F


def softmax(x, dim: int, onnx_trace: bool = False):
    return F.softmax(x.float(), dim=dim) if onnx_trace else F.softmax(x, dim=dim, dtype=torch.float32)


def log_softmax(x, dim: int, onnx_trace: bool = False):
    return F.log_softmax(x.float(), dim=dim) if onnx_trace else F.log_softmax(x, dim=dim, dtype=torch.float32)


def fill_with_neg_inf(t):
    return t.float().fill_(float("-inf")).type_as(t)


def new_arange(x, *size):
    if len(size) == 0:
        size = x.size()
    return torch.arange(size[-1], device=x.device).expand(*size).contiguous()


def item(tensor):
    if hasattr(tensor, "item"):
        return tensor.item()
    if hasattr(tensor, "__getitem__"):
        return tensor[0]
    return tensor


def eval_str_list(x, type=float):
    if x is None:
        return None
    if isinstance(x, str):
        x = eval(x)
    try:
        return list(map(type, x))
    except TypeError:
        return [type(x)]


def gelu(x):
    return torch.nn.functional.gelu(x.float()).type_as(x)


def get_activation_fn(activation: str):
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return gelu
    if activation == "tanh":
        return torch.tanh
    if activation == "linear":
        return lambda x: x
    raise RuntimeError(f"--activation-fn {activation} not supported")


def get_available_activation_fns():
    return ["relu", "gelu", "tanh", "linear"]


def strip_pad(tensor, pad):
    return tensor[tensor.ne(pad)]


def move_to_cuda(sample, device=None):
    return sample


def parse_embedding(path):
    raise NotImplementedError


def load_embedding(embed_dict, vocab, embedding):
    raise NotImplementedError


def extract_hard_alignment(*a, **k):
    raise NotImplementedError


def extract_soft_alignment(*a, **k):
    raise NotImplementedError


def collate_tokens(values, pad_idx, eos_idx=None, left_pad=False, move_eos_to_beginning=False, pad_to_length=None,
                   pad_to_multiple=1, pad_to_bsz=None):
    size = max(v.size(0) for v in values)
    size = size if pad_to_length is None else max(size, pad_to_length)
    res = values[0].new(len(values), size).fill_(pad_idx)
    for i, v in enumerate(values):
        dst = res[i][size - len(v):] if left_pad else res[i][: len(v)]
        dst.copy_(v)
    return res
