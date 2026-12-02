"""Checks for the A6 study additions: plan derivation (pure Python) and the new model/optimizer code."""
import math
import tempfile
import unittest
from pathlib import Path

from experiments.a6_generalization import assignment_plan as plan

try:
    import torch
    torch.zeros(1).numpy()
except Exception:  # Local machines without a working torch/numpy pair: plan tests still run.
    torch = None


class PlanTests(unittest.TestCase):
    def test_names_unique_and_costs_positive(self):
        for edge in (False, True):
            specs = plan.simulate(edge)
            names = [s['name'] for s in specs]
            self.assertEqual(len(names), len(set(names)))
            self.assertTrue(all(s['units'] > 0 for s in specs))

    def test_worst_case_bounded_and_typical_has_confirmations(self):
        typical, worst = plan.simulate(False), plan.simulate(True)
        self.assertLess(sum(s['units'] for s in worst), 100)
        parts = {(s['part'], s['tier']) for s in typical}
        for needed in (('1b', 'B'), ('1c', 'B'), ('2a', 'B'), ('2b', 'B'), ('3c', 'B'), ('4a', 'B'),
                       ('4b', 'B'), ('4c', 'A'), ('4c', 'B'), ('4d', 'C')):
            self.assertIn(needed, parts)

    def test_dropout_bank_uses_selected_rate(self):
        specs = plan.wave1()
        results = {s['name']: dict(status='complete', validation_nll=1.3) for s in specs}
        results[plan.PREFIX + 'dropout-p0.15-s42']['validation_nll'] = 1.25
        bank = [s for s in plan.derive(specs, results) if s['part'] == '2b']
        self.assertEqual({s['cfg']['attention_dropout'] for s in bank}, {0.15})
        self.assertEqual({s['cfg']['seed'] for s in bank}, {43, 44, 45, 46})
        self.assertTrue(all(s['logits'] for s in bank))

    def test_pending_group_blocks_derivation_and_skips_unblock(self):
        specs = plan.wave1()
        results = {s['name']: dict(status='complete', validation_nll=1.3) for s in specs}
        del results[plan.PREFIX + 'sam-rho0.05-s42']
        self.assertFalse(any(s['name'].startswith(plan.PREFIX + 'sam-') for s in plan.derive(specs, results)))
        results[plan.PREFIX + 'sam-rho0.05-s42'] = dict(status='skipped', validation_nll=None)
        self.assertTrue(any(s['name'] == plan.PREFIX + 'sam-rho0.01-s43' for s in plan.derive(specs, results)))

    def test_boundary_extension_then_settles(self):
        specs = plan.wave1()
        results = {s['name']: dict(status='complete', validation_nll=1.3) for s in specs}
        results[plan.PREFIX + 'hyperball-lr0.03-s42']['validation_nll'] = 1.2
        new = plan.derive(specs, results)
        ext = [s for s in new if s['tier'] == 'D' and s['group'] == 'hyperball']
        self.assertEqual([s['cfg']['lr'] for s in ext], [0.1])
        specs += new
        results[ext[0]['name']] = dict(status='complete', validation_nll=1.25)
        confirm = [s for s in plan.derive(specs, results) if s['name'].startswith(plan.PREFIX + 'hyperball-lr0.03-s43')]
        self.assertEqual(len(confirm), 1)

    def test_supplied_scratch_cells_are_not_trained(self):
        names = {s['name'] for s in plan.simulate(False)}
        for name in plan.SUPPLIED:
            self.assertNotIn(plan.PREFIX + name, names)


@unittest.skipIf(torch is None, 'torch unavailable')
class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_loop2_matches_dense_parameters_with_more_applications(self):
        from experiments.a6_generalization.common import Config
        from experiments.a6_generalization import models
        dense = models.build(Config(width=64, context=16))
        loop2 = models.build(Config(width=64, context=16, architecture='loop2'))
        count = lambda m: sum(p.numel() for p in {id(p): p for p in m.parameters()}.values())
        self.assertEqual(len(loop2.model.layers), 14)
        self.assertLess(abs(count(loop2) - count(dense)) / count(dense), 0.01)

    def test_muon_reduces_loss_and_matches_adamw_shrink(self):
        from experiments.a6_generalization.common import Config
        from experiments.a6_generalization import models, optimizers, training
        c = Config(width=64, depth=2, context=16, optimizer='muon', lr=0.02)
        m = models.build(c)
        opt = optimizers.build(m, c)
        muon = [g for g in opt.param_groups if g['kind'] == 'muon'][0]
        self.assertTrue(math.isclose(muon['lr'] * muon['decay'], c.adam_lr * c.wd))
        ids = torch.randint(0, 19, (4, 16))
        first = None
        for _ in range(15):
            opt.zero_grad()
            loss = training.nll(m(ids), ids)
            loss.backward()
            opt.step()
            first = first or float(loss)
        self.assertLess(float(loss), first)

    def test_history_records_train_nll_and_seconds(self):
        from unittest import mock
        import numpy as np
        from experiments.a6_generalization.common import Config
        from experiments.a6_generalization import training
        rows = np.random.default_rng(0).integers(0, 19, (40, 16)).astype(np.uint8)
        c = Config(width=32, depth=2, context=16, ntrain=40, epochs=1, batch=8, micro_batch=4)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(training, 'data', lambda cfg, root=None: (rows, rows[:8])):
            h = training.train(c, output=Path(tmp), device='cpu')
        self.assertTrue(all('train_nll' in p and 'seconds' in p for p in h))

    def test_multi_radius_sharpness_matches_supplied_probe(self):
        from experiments.a6_generalization.common import Config
        from experiments.a6_generalization import models
        from experiments.a6_generalization.p3_optimization import directional_sharpness
        import importlib
        try:
            runner = importlib.import_module('experiments.a6_generalization.run_assignment')
        except Exception as exc:  # modal missing locally
            self.skipTest(str(exc))
        m = models.build(Config(width=32, depth=2, context=16))
        ids = torch.randint(0, 19, (2, 16))
        ref = directional_sharpness(m, ids, radius=0.05)
        mine = runner.sharpness(m, ids, radii=(0.05,))
        self.assertAlmostEqual(ref['max_loss_increase'], mine['directional']['0.05']['max_loss_increase'], places=4)


if __name__ == '__main__':
    unittest.main()
