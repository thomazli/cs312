"""Matched A5 extensions: annealed exploration and scaled shared updates."""
import torch
from torch import nn
from .p3_moe import MoELM
from .p4_looping import LoopLM


class ScheduledMoE(MoELM):
    def __init__(self, config, *, decay_noise=False, noise_steps=9375,
                 quantile_rate=1., **kwargs):
        super().__init__(config, **kwargs)
        self.decay_noise, self.noise_steps = decay_noise, noise_steps
        self.quantile_rate = quantile_rate
        self.base_noise = self.model.layers[0].mlp.noise
        self.register_buffer('noise_updates', torch.tensor(0, dtype=torch.long))

    def forward(self, *args, **kwargs):
        factor = max(0., 1.-int(self.noise_updates)/self.noise_steps) if self.decay_noise else 1.
        for block in self.model.layers:
            block.mlp.noise = self.base_noise*factor
        return super().forward(*args, **kwargs)

    def finish_step(self):
        for block in self.model.layers:
            router = block.mlp
            old = router.bias.clone()
            router.finish_step()
            router.bias.lerp_(old, 1.-self.quantile_rate)
        self.noise_updates.add_(1)


class ScaledBlock(nn.Module):
    def __init__(self, block, scale):
        super().__init__()
        self.block = block
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, h, *args, **kwargs):
        return h + self.scale*(self.block(h, *args, **kwargs)-h)


class ScaledLoop(LoopLM):
    def __init__(self, config, *, residual_scale=.5, **kwargs):
        super().__init__(config, **kwargs)
        wrappers = {}
        for i in range(1, len(self.model.layers)-1):
            block = self.model.layers[i]
            if id(block) not in wrappers:
                wrappers[id(block)] = ScaledBlock(block, residual_scale)
            self.model.layers[i] = wrappers[id(block)]
