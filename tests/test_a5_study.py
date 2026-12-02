"""Checks for the new experiment controls and compute accounting."""
import unittest
from dataclasses import replace
import torch
from experiments.a5_capacity.assignment_plan import specs, counts
from experiments.a5_capacity.accounting import costs
from experiments.a5_capacity.sweeps import config
from experiments.a5_capacity.p1_depth_width import architecture, training_flops
from experiments.a5_capacity.explorations import ScaledLoop, ScheduledMoE
from model_config import LMConfig


def tiny():return LMConfig('tiny',32,8,16,32,8,2,2,head_dim=8)


class Study(unittest.TestCase):
    def test_budget_and_controls(self):
        self.assertEqual(counts(),dict(P2=19,spam=5,P3=40,P4=40))
        rows=specs();self.assertEqual(len({x['run_name'] for x in rows}),104)
        names={x['variant'] for x in rows}
        for name in ['moe-unit','moe-frozen-unit','loop-reset','unique-reset','loop-to-unique','unique-to-loop']:
            self.assertIn(name,names)

    def test_compute_conventions(self):
        base=config('dense');dense=costs(base)
        self.assertEqual(dense['training_flops'],training_flops(architecture()))
        loop=costs(config('loop-r6'))
        self.assertEqual(loop['training_flops'],dense['training_flops'])
        top1=costs(config('moe-learned'));full=costs(config('moe-full'))
        self.assertGreater(full['training_flops'],top1['training_flops'])
        self.assertLess(top1['training_flops']/dense['training_flops'],1.01)

    def test_scaled_sharing_and_gradient(self):
        m=ScaledLoop(tiny(),passes=6,residual_scale=.5)
        self.assertIs(m.model.layers[1],m.model.layers[2])
        x=torch.randint(32,(1,8));m(x).sum().backward()
        self.assertIsNotNone(m.model.layers[1].scale.grad)
        self.assertTrue(torch.isfinite(m.model.layers[1].scale.grad))

    def test_noise_schedule_state_and_eval(self):
        m=ScheduledMoE(tiny(),router=dict(noise=.2),decay_noise=True,noise_steps=2)
        x=torch.randint(32,(1,8));m.finish_step();m(x)
        self.assertAlmostEqual(m.model.layers[0].mlp.noise,.1)
        other=ScheduledMoE(tiny(),router=dict(noise=.2),decay_noise=True,noise_steps=2)
        other.load_state_dict(m.state_dict());other.eval()
        torch.testing.assert_close(other(x),other(x))
        other.finish_step();other(x)
        self.assertEqual(other.model.layers[0].mlp.noise,0.)

if __name__=='__main__':unittest.main()
