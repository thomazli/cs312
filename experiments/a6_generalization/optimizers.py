"""AdamW, the course Hyperball update, and Muon (P3d); SAM's two passes are in training.py."""

import torch
from optimizers import build_optimizer

# The same fallback-LR ratio used by the instructor's AdamH implementation.
ADAM_LR_RATIO = 0.000656 / 0.00630


class Hyperball(torch.optim.Optimizer):
    def __init__(self, model, lr):
        matrices = {id(m.weight) for m in model.modules() if isinstance(m, torch.nn.Linear)}
        groups = [
            dict(
                params=[
                    p
                    for p in model.parameters()
                    if p.requires_grad and (id(p) in matrices) == selected
                ],
                lr=lr if selected else lr * ADAM_LR_RATIO,
                hyperball=selected,
            )
            for selected in (True, False)
        ]
        super().__init__(groups, dict(betas=(0.9, 0.95), eps=1e-8))

    @torch.no_grad()
    def step(self, closure=None):
        # Form Adam directions explicitly so projection occurs on each tensor.
        for g in self.param_groups:
            b1, b2 = g['betas']
            for p in g['params']:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s.update(step=0, mean=torch.zeros_like(p), variance=torch.zeros_like(p))
                s['step'] += 1
                s['mean'].lerp_(p.grad, 1 - b1)
                s['variance'].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                direction = (s['mean'] / (1 - b1 ** s['step'])) / (
                    s['variance'].sqrt() / (1 - b2 ** s['step']) ** 0.5 + g['eps']
                )
                if g['hyperball']:
                    radius = p.norm()
                    candidate = p - g['lr'] * direction * radius / direction.norm().clamp_min(1e-10)
                    p.copy_(candidate * radius / candidate.norm().clamp_min(1e-10))
                else:
                    p.add_(direction, alpha=-g['lr'])


def orthogonalize(g, steps=5):
    """Quintic Newton-Schulz iteration toward the nearest semi-orthogonal matrix (bf16)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        s = x @ x.T
        x = a * x + (b * s + c * s @ s) @ x
    return (x.T if tall else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for hidden Linear matrices; Adam(W) for embeddings, output head and gains.

    Muon matrices use decoupled decay matched to the AdamW baseline's per-step shrink:
    lr_muon * decay = adam_lr * wd, so only the update geometry changes.
    """

    def __init__(self, model, lr, wd, adam_lr, momentum=0.95):
        from optimizers import build_masked_weight_decay_parameter_groups

        head = {id(model.lm_head.weight)}
        hidden = {
            id(m.weight)
            for m in model.modules()
            if isinstance(m, torch.nn.Linear) and id(m.weight) not in head and m.weight.requires_grad
        }
        decayed = {
            id(p) for g in build_masked_weight_decay_parameter_groups(model, wd) if g['weight_decay'] > 0
            for p in g['params']
        }
        params = [p for p in model.parameters() if p.requires_grad]
        groups = [dict(params=[p for p in params if id(p) in hidden], lr=lr, kind='muon',
                       decay=adam_lr * wd / lr)]
        for decay in (True, False):
            chosen = [p for p in params if id(p) not in hidden and (id(p) in decayed) == decay]
            if chosen:
                groups.append(dict(params=chosen, lr=adam_lr, kind='adam', decay=wd if decay else 0.0))
        super().__init__(groups, dict(momentum=momentum, betas=(0.9, 0.95), eps=1e-8))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                s = self.state[p]
                p.mul_(1 - g['lr'] * g['decay'])
                if g['kind'] == 'muon':
                    if not s:
                        s['momentum'] = torch.zeros_like(p)
                    s['momentum'].lerp_(p.grad, 1 - g['momentum'])
                    update = orthogonalize(p.grad.lerp(s['momentum'], g['momentum']))
                    p.add_(update, alpha=-g['lr'] * max(1.0, p.size(0) / p.size(1)) ** 0.5)
                else:
                    b1, b2 = g['betas']
                    if not s:
                        s.update(step=0, mean=torch.zeros_like(p), variance=torch.zeros_like(p))
                    s['step'] += 1
                    s['mean'].lerp_(p.grad, 1 - b1)
                    s['variance'].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    denom = (s['variance'] / (1 - b2 ** s['step'])).sqrt() + g['eps']
                    p.addcdiv_(s['mean'] / (1 - b1 ** s['step']), denom, value=-g['lr'])


def build(model, config):
    if config.optimizer == 'hyperball':
        if config.wd != 0:
            raise ValueError('Hyperball uses WD0; tune its LR independently.')
        return Hyperball(model, config.lr)
    if config.optimizer == 'muon':
        return Muon(model, config.lr, config.wd, config.adam_lr)
    if config.optimizer not in ('adamw', 'sam'):
        raise ValueError('Add exploratory optimizers here.')
    wd = 0.0 if config.adaptation == 'toward_initialization' else config.wd
    return build_optimizer(model, 'adamw', config.lr, wd, beta1=0.9, beta2=0.95)
