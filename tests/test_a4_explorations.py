"""Causality, equation, persistence and offline-metric checks for A4 additions."""
import contextlib,io,json,tempfile,unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from data import TokenDatasetConfig
from model_config import LMConfig
from model_io import load_model,save_model
from train import build_model,train
from experiments.a4_stability.common import training_config
from experiments.a4_stability.explorations import EXTRA_VARIANTS,NormalizedMinimalCell,NoResetCell

TINY=LMConfig('tiny',32,8,16,32,2,2,2,head_dim=8)

class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_new_models_causal_gradients_and_reload(self):
        for _,cls,_ in EXTRA_VARIANTS.values():
            with self.subTest(cls=cls.__name__), tempfile.TemporaryDirectory() as folder:
                cfg=training_config(cls,problem=3,model_config=TINY,precision='fp32',torch_compile_mode=None)
                with contextlib.redirect_stdout(io.StringIO()):model=build_model(cfg,'cpu')
                x=torch.arange(16).reshape(2,8);y=x.clone();y[:,5:]=(y[:,5:]+2)%32
                a=model(x)
                torch.testing.assert_close(a[:,:5],model(y)[:,:5])
                a[:,-1].square().sum().backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
                save_model(model,folder,metadata={'model_builder':cfg.model_builder,'qk_norm':cfg.qk_norm})
                torch.testing.assert_close(load_model(folder)(x),a,rtol=0,atol=0)

    def test_normalized_minimal_equation_and_bound(self):
        cell=NormalizedMinimalCell(TINY);x=torch.randn(2,16);h=torch.rand(2,16)*2-1
        z=cell.update.input(x).sigmoid()
        expected=(1-z)*h+z*torch.tanh(cell.candidate_norm(cell.input(x)+cell.hidden(h)))
        actual=cell.step(cell.project(x),h)
        torch.testing.assert_close(actual,expected)
        self.assertTrue((actual.abs()<=1).all())

    def test_file_callback_keeps_rms_and_applied_lr(self):
        cls=EXTRA_VARIANTS['rnn-adaptivehalf'][1]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for split in ('train','val'):
                p=root/split;p.mkdir()
                np.random.default_rng(3).integers(0,32,(8,8),dtype=np.uint16).tofile(p/'tokens.bin')
                (p/'metadata.json').write_text(json.dumps(dict(dtype='uint16',num_sequences=8,seq_len=8)))
            cfg=training_config(cls,problem=3,model_config=TINY,precision='fp32',torch_compile_mode=None,
                train_dataset=TokenDatasetConfig('train','test',8,path=str(root/'train')),
                val_dataset=TokenDatasetConfig('val','test',8,path=str(root/'val')),
                num_train_sequences=8,batch_size=4,num_epochs=1.,num_evals=2,warmup_steps=0,
                wandb_online=False,data_seed=None,model_dir=str(root/'models'))
            rows=[]
            with patch('torch.cuda.device_count',return_value=0),contextlib.redirect_stdout(io.StringIO()):
                train(cfg,metrics_callback=rows.append)
            trained=[r for r in rows if 'train_loss' in r]
            self.assertEqual(len(trained),2)
            self.assertEqual(trained[0]['learning_rate_applied'],cfg.learning_rate)
            self.assertGreater(trained[0]['logging/rms/global/gradient'],0)
            self.assertIn('val_loss',rows[-1])

if __name__=='__main__':unittest.main()
