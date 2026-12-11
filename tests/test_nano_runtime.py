import runpy
import unittest
from unittest.mock import patch

import torch

from run import HERE, MODELS, SIZE, load_model, stage_timings


class NanoRuntimeTests(unittest.TestCase):
    def test_benchmark_without_torch_inference_mode(self):
        if hasattr(torch, 'inference_mode'):
            self.addCleanup(setattr, torch, 'inference_mode', torch.inference_mode)
            del torch.inference_mode
        benchmark = runpy.run_path(str(HERE/'run.py'))

        def forward(x):
            self.assertFalse(torch.is_grad_enabled())
            return x + 1

        with torch.enable_grad():
            depth, _ = benchmark['measure'](forward, torch.zeros(1, 1, SIZE, SIZE), 1, 1)
            self.assertTrue(torch.is_grad_enabled())
        self.assertTrue((depth == 1).all())

    def test_retired_student_is_rejected_before_weights_are_opened(self):
        name = 'spatialdist_1.5M'
        with patch.dict(MODELS, {name: {'source_sha256': 'non-release student'}}):
            with self.assertRaisesRegex(ValueError, 'not from the official ZipDepth release'):
                load_model(name, 'cpu')

    @torch.no_grad()
    def test_fusion_preserves_depth_on_uneven_pyramid(self):
        name = 'spatialdist_1.5M'
        reference = load_model(name, 'cpu')
        optimized = load_model(name, 'cpu', runtime='nano')
        x = torch.linspace(0, 1, 3*98*130).reshape(1, 3, 98, 130)
        self.assertFalse(any(isinstance(m, torch.nn.BatchNorm2d) for m in optimized.modules()))
        torch.testing.assert_close(optimized(x), reference(x), rtol=3e-5, atol=2e-6)

    @torch.no_grad()
    def test_diagnostics_leave_forward_untouched(self):
        model = load_model('spatialdist_3.4M', 'cpu', runtime='nano')
        x = torch.zeros(1, 3, 96, 128)
        before = model(x)
        timings = stage_timings(model, x, 2)
        self.assertEqual(len(timings), 5)
        self.assertTrue(all(v > 0 for v in timings.values()))
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()))
        torch.testing.assert_close(model(x), before)
