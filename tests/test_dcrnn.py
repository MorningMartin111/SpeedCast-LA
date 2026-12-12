"""Directed diffusion and the DCRNN model contract on the shared fixture."""

import argparse
import csv
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from traffic.data.dataset import load_bundle
from traffic.data.fixture import generate_fixture
from traffic.eval.io import read_predictions
from traffic.eval.run import score_run
from traffic.models.dcrnn import DCRNN
from traffic.models.dcrnn.model import diffusion_supports
from traffic.models.dcrnn.predict import predict
from traffic.models.dcrnn.train import train


class DCRNNTests(unittest.TestCase):
    def test_weighted_diffusion_in_both_directions_with_an_isolated_node(self):
        adjacency = torch.tensor([
            [0., 1., 3., 0.],
            [0., 0., 2., 0.],
            [0., 0., 0., 0.],
            [0., 0., 0., 0.],
        ])
        signal = torch.tensor([2., 4., 8., 16.])
        expected = torch.tensor([
            [2., 4., 8., 16.],  # Identity
            [7., 8., 0., 0.],   # One forward step
            [2., 0., 0., 0.],   # Two forward steps
            [0., 2., 2.8, 0.],  # One reverse step
            [0., 0., 0.8, 0.],  # Two reverse steps
        ])

        torch.testing.assert_close(diffusion_supports(adjacency, steps=2) @ signal, expected)

    def test_fixture_forward_and_masked_mae_backward(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "fixture"
            generate_fixture(data)
            bundle = load_bundle(data)
            batch = next(iter(DataLoader(bundle.dataset("train"), batch_size=2)))

        model = DCRNN(bundle.adj_dir, hidden_channels=8)
        standardized = model(batch["x"])
        self.assertEqual(batch["x"].shape, (2, 12, 3, 3))
        self.assertEqual(standardized.shape, (2, 12, 3))
        self.assertTrue(torch.isfinite(standardized).all())
        pred_mph = standardized * bundle.std_mph + bundle.mean_mph
        mask = batch["y_mask"]
        loss = (pred_mph[mask] - batch["y_mph"][mask]).abs().mean()
        loss.backward()

        for name, parameter in model.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        for stack in (model.encoder, model.decoder):
            self.assertTrue(any(torch.count_nonzero(parameter.grad) for parameter in stack.parameters()))

    def test_fixture_checkpoint_export_and_scoring(self):
        config = Path(__file__).resolve().parents[1] / "configs" / "dcrnn.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, run_dir = root / "fixture", root / "run"
            generate_fixture(data)
            train_args = argparse.Namespace(data=data, run_dir=run_dir, config=config, seed=42,
                                            device="cpu", max_epochs=1)
            with redirect_stdout(StringIO()):
                metadata = train(train_args)
            self.assertEqual(metadata["epochs_completed"], 1)
            self.assertEqual(metadata["best_epoch"], 1)
            self.assertTrue(metadata["smoke_only"])
            self.assertTrue((run_dir / "best.pt").is_file())

            predict(argparse.Namespace(data=data, run_dir=run_dir, device="cpu", split="val"))
            predictions = read_predictions(run_dir, "val", load_bundle(data))
            self.assertEqual(predictions.shape, (1, 12, 3))
            metrics_path = score_run(data, run_dir, "val")
            with metrics_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["horizon_step"] for row in rows], ["3", "6", "12", "all12"])
            self.assertEqual(int(rows[-1]["n"]), 36)
            self.assertAlmostEqual(float(rows[-1]["mae_mph"]), metadata["val_mae_mph"])
