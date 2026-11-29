import torch
import torch.nn as nn

from .. import utils
from ..incremental_decoding_utils import with_incremental_state


def register_model(name):
    return lambda cls: cls


def register_model_architecture(model_name, arch_name):
    return lambda fn: fn


class FairseqEncoder(nn.Module):
    def __init__(self, dictionary):
        super().__init__()
        self.dictionary = dictionary

    def forward_torchscript(self, net_input):
        encoder_input = {k: v for k, v in net_input.items() if k != "prev_output_tokens"}
        return self.forward(**encoder_input)

    def upgrade_state_dict_named(self, state_dict, name):
        return state_dict


class FairseqDecoder(nn.Module):
    def __init__(self, dictionary):
        super().__init__()
        self.dictionary = dictionary
        self.onnx_trace = False
        self.adaptive_softmax = None

    def get_normalized_probs(self, net_output, log_probs, sample=None):
        return self.get_normalized_probs_scriptable(net_output, log_probs, sample)

    def get_normalized_probs_scriptable(self, net_output, log_probs, sample=None):
        logits = net_output[0]
        if log_probs:
            return utils.log_softmax(logits, dim=-1, onnx_trace=self.onnx_trace)
        return utils.softmax(logits, dim=-1, onnx_trace=self.onnx_trace)

    def upgrade_state_dict_named(self, state_dict, name):
        return state_dict


@with_incremental_state
class FairseqIncrementalDecoder(FairseqDecoder):
    def reorder_incremental_state(self, incremental_state, new_order):
        pass

    def reorder_incremental_state_scripting(self, incremental_state, new_order):
        for module in self.modules():
            if hasattr(module, "reorder_incremental_state"):
                result = module.reorder_incremental_state(incremental_state, new_order)
                if result is not None:
                    incremental_state = result


class BaseFairseqModel(nn.Module):
    def get_targets(self, sample, net_output):
        return sample["target"]

    def get_normalized_probs_scriptable(self, net_output, log_probs, sample=None):
        if hasattr(self, "decoder"):
            return self.decoder.get_normalized_probs(net_output, log_probs, sample)
        raise NotImplementedError

    def prepare_for_inference_(self, cfg):
        self.eval()

    def upgrade_state_dict_named(self, state_dict, name):
        return state_dict


class FairseqEncoderDecoderModel(BaseFairseqModel):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def max_decoder_positions(self):
        return self.decoder.max_positions()
