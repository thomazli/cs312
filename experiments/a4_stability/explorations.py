"""Explicit, separately named A4 depth and temporal interventions."""
import torch
from torch import nn
from .p1_transformer_depth import Transformer, NoResidual
from .p2_rnn_depth import ModernRNN, TanhCell
from .p4_recurrent_updates import GRU, GRUCell, Gate


class AdaptiveHalf:
    """Learn a token-wise convex mix of the last two depth streams, then inject F.

    The first branch has the ordinary identity skip. No second temporal state.
    """
    residual_type = NoResidual

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.depth_gates = nn.ModuleList(nn.Linear(config.hidden_size, 1)
                                        for _ in range(len(self.branches())-1))
        self.depth_gates.to(dtype=next(self.parameters()).dtype)

    def run_depth(self, x, **context):
        previous = None
        for j, branch in enumerate(self.branches()):
            if previous is None:
                carry = x
            else:
                gate = self.depth_gates[j-1](branch.norm(x)).sigmoid()
                carry = gate*x + (1-gate)*previous
            previous, x = x, carry + branch(x, **context)
        return x


class AdaptiveHalfTransformer(AdaptiveHalf, Transformer):
    pass


class AdaptiveHalfRNN(AdaptiveHalf, ModernRNN):
    pass


class ConstantGate(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def project(self, x):
        return x[..., :1]

    def forward(self, projected, h):
        return torch.full_like(h, self.value)


class InputGate(Gate):
    def __init__(self, config):
        super().__init__(config)
        del self.hidden

    def forward(self, projected, h):
        return projected.sigmoid()


class NoResetCell(GRUCell):
    def make_reset(self, config):
        return ConstantGate(1.)


class FixedUpdateCell(GRUCell):
    def make_update(self, config):
        return ConstantGate(.5)


class InputUpdateCell(GRUCell):
    def make_update(self, config):
        return InputGate(config)


class InputResetCell(GRUCell):
    def make_reset(self, config):
        return InputGate(config)


class NoCarryCell(GRUCell):
    def combine(self, h, candidate, z):
        return z*candidate


class LinearCandidateCell(GRUCell):
    def step(self, projected, h):
        x, rx, zx = projected
        r, z = self.reset(rx, h), self.update(zx, h)
        return self.combine(h, x + self.hidden(r*h), z)


class MinimalCell(NoResetCell, InputUpdateCell):
    """Ablation: no reset, input-only write gate, same bounded candidate."""
    pass


class NormalizedMinimalCell(MinimalCell):
    """Proposal: normalize candidate preactivation, keep bounded write and carry.

    h'=(1-z(x))*h+z(x)*tanh(LayerNorm(Wx+Uh)); h is the only memory.
    """
    def __init__(self, config):
        super().__init__(config)
        self.candidate_norm = nn.LayerNorm(config.hidden_size)

    def step(self, projected, h):
        x, _, zx = projected
        z = self.update(zx, h)
        candidate = torch.tanh(self.candidate_norm(x + self.hidden(h)))
        return self.combine(h, candidate, z)


class NoResetGRU(GRU):
    cell_type = NoResetCell


class FixedUpdateGRU(GRU):
    cell_type = FixedUpdateCell


class InputUpdateGRU(GRU):
    cell_type = InputUpdateCell


class InputResetGRU(GRU):
    cell_type = InputResetCell


class NoCarryGRU(GRU):
    cell_type = NoCarryCell


class LinearCandidateGRU(GRU):
    cell_type = LinearCandidateCell


class MinimalGRU(GRU):
    cell_type = MinimalCell


class NormalizedMinimalGRU(GRU):
    cell_type = NormalizedMinimalCell


EXTRA_VARIANTS = {
    'd8-adaptivehalf': (3, AdaptiveHalfTransformer, .003),
    'rnn-adaptivehalf': (3, AdaptiveHalfRNN, .001),
    'gru-no-reset': (4, NoResetGRU, .003),
    'gru-fixed-update': (4, FixedUpdateGRU, .003),
    'gru-input-update': (4, InputUpdateGRU, .003),
    'gru-input-reset': (4, InputResetGRU, .003),
    'gru-no-carry': (4, NoCarryGRU, .003),
    'gru-linear-candidate': (4, LinearCandidateGRU, .003),
    'gru-minimal': (4, MinimalGRU, .003),
    'gru-normalized-minimal': (4, NormalizedMinimalGRU, .003),
}


def register():
    from .sweeps import VARIANTS, Variant
    VARIANTS.update({name: Variant(*spec) for name,spec in EXTRA_VARIANTS.items()})
