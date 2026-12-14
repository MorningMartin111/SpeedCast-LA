"""Model, calendar and checkpoint checks on the shared three-sensor bundle."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from traffic.data.dataset import load_bundle
from traffic.data.fixture import generate_fixture
from traffic.models.staeformer.checkpoint import restore_model
from traffic.models.staeformer.model import AttentionBlock, STAEformer

SMALL_CONFIG = {
    "speed_embedding_dim": 4, "tod_embedding_dim": 4, "dow_embedding_dim": 4,
    "adaptive_embedding_dim": 4, "feed_forward_dim": 24, "num_heads": 2,
    "num_layers": 1, "dropout": 0.0,
}


class STAEformerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        generate_fixture(cls.root / "data")
        cls.bundle = load_bundle(cls.root / "data")
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, threads)

    def test_attention_axes_and_horizons_with_single_item_batches(self):
        for nodes in (3, 207):
            with self.subTest(nodes=nodes), torch.inference_mode():
                model = STAEformer(nodes, SMALL_CONFIG).eval()
                axes = []
                model.temporal.register_forward_pre_hook(lambda _, inputs: axes.append(tuple(inputs[0].shape)))
                model.spatial.register_forward_pre_hook(lambda _, inputs: axes.append(tuple(inputs[0].shape)))
                model.forecast.weight.zero_()
                model.forecast.bias.copy_(torch.arange(1, 13))
                output = model(torch.zeros(1, 12, nodes, 3))
                self.assertEqual(axes, [(nodes, 12, 16), (12, nodes, 16)])
                self.assertEqual(tuple(output.shape), (1, 12, nodes))
                torch.testing.assert_close(output[0, 2], torch.full((nodes,), 3.0))
                torch.testing.assert_close(output[0, 11], torch.full((nodes,), 12.0))

    def test_calendar_indices_use_bundle_order_and_reject_invalid_slots(self):
        model = STAEformer(3, SMALL_CONFIG).eval()
        sample = self.bundle.dataset("val")[0]
        history = sample["x"].unsqueeze(0)
        indices = []
        model.tod_embedding.register_forward_pre_hook(lambda _, inputs: indices.append(inputs[0][0, :, 0]))
        model.dow_embedding.register_forward_pre_hook(lambda _, inputs: indices.append(inputs[0][0, :, 0]))
        with torch.inference_mode():
            model(history)
            history[..., 1] = 7 / 288
            model(history)
            history[..., 1] = 1
            with self.assertRaisesRegex(ValueError, "Calendar"):
                model(history)
        origin = int(sample["origin_idx"])
        torch.testing.assert_close(indices[0], torch.from_numpy(self.bundle.tod_slot[origin - 11:origin + 1]))
        torch.testing.assert_close(indices[1], torch.from_numpy(self.bundle.dow[origin - 11:origin + 1]))
        torch.testing.assert_close(indices[2], torch.full((12,), 7))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for aligned attention")
    def test_cuda_attention_alignment_preserves_values_and_gradients(self):
        block = AttentionBlock(152, 4, 256, 0.0).cuda()
        history = torch.randn(3, 19, 152, device="cuda", requires_grad=True)
        expected = block.attention(history, history, history, need_weights=False)[0]
        actual = block._attend(history)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        actual_grad, = torch.autograd.grad(actual.square().sum(), history)
        expected_grad, = torch.autograd.grad(expected.square().sum(), history)
        torch.testing.assert_close(actual_grad, expected_grad, atol=3e-6, rtol=3e-5)

    def test_tiny_overfit_checkpoint_reload_and_future_independence(self):
        torch.manual_seed(42)
        bundle = self.bundle
        batch = next(iter(DataLoader(bundle.dataset("train"), batch_size=2)))
        model = STAEformer(3, SMALL_CONFIG)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        def objective():
            mph = model(batch["x"]) * bundle.std_mph + bundle.mean_mph
            return (mph - batch["y_mph"])[batch["y_mask"]].abs().mean()

        start = objective().item()
        for _ in range(25):
            optimizer.zero_grad(set_to_none=True)
            objective().backward()
            optimizer.step()
        self.assertLess(objective().item(), start / 2)

        checkpoint = self.root / "best.pt"
        torch.save(dict(state_dict=model.state_dict(), config=SMALL_CONFIG, data_id=bundle.data_id,
                        sensor_ids=bundle.sensor_ids), checkpoint)
        restored = restore_model(checkpoint, bundle, SMALL_CONFIG, torch.device("cpu"))
        changed_truth = bundle.speed_mph.copy()
        last_input = int(bundle.origins["val"][0])
        changed_truth[last_input + 1:last_input + 13] += 150
        original = bundle.dataset("val")[0]
        changed = replace(bundle, speed_mph=changed_truth).dataset("val")[0]
        self.assertFalse(torch.equal(original["y_mph"], changed["y_mph"]))
        with torch.inference_mode():
            expected = model.eval()(original["x"].unsqueeze(0))
            actual = restored(changed["x"].unsqueeze(0))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        for altered in (replace(bundle, sensor_ids=bundle.sensor_ids[::-1]), replace(bundle, data_id="different")):
            with self.assertRaisesRegex(ValueError, "data_id or ordered sensor IDs"):
                restore_model(checkpoint, altered, SMALL_CONFIG, torch.device("cpu"))
