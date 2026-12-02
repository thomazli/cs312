"""A controlled change of coordinates, without changing the physical AdamW update."""
import torch
from torch import nn
from torch.nn import functional as F
from modeling import AutoregressiveLM


class GainHead(nn.Linear):
    def forward(self, x):
        return F.linear(x, self.weight * self.gain, self.bias)


class CoordinateLM(AutoregressiveLM):
    def __init__(self, config, *, head_gain=1.0, **kwargs):
        if kwargs.get('tie_word_embeddings'):
            raise ValueError('The coordinate experiment requires untied head weights.')
        super().__init__(config, **kwargs)
        if head_gain <= 0:
            raise ValueError('head_gain must be positive')
        # build_model resets the seed before initializing every module, so the
        # extra constructor does not change the initialized physical weights.
        head = self.lm_head
        self.lm_head = GainHead(head.in_features, head.out_features, bias=False,
                                device=head.weight.device, dtype=head.weight.dtype)
        self.lm_head.gain = float(head_gain)

    def post_initialize(self):
        with torch.no_grad():
            self.lm_head.weight.div_(self.lm_head.gain)

    def optimizer_coordinate_scales(self):
        return {self.lm_head.weight: self.lm_head.gain}
