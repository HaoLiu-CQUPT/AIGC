"""只用合成输入，与归档版逐项核对。无需数据、GPU 或服务器锁文件。"""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from aigc import config, metrics, quality, training
from aigc.inference import predict_batch
from aigc.model import JPEGResponse

ARCHIVE = Path(__file__).resolve().parents[1] / "archive" / "results"
R21 = ARCHIVE / "R21_adaptive_jpeg8_20261124"
R37 = ARCHIVE / "R37_R29_per_detector_d_20261214"
CFG = json.loads((R37 / "config.json").read_text(encoding="utf-8"))


def reference(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, r07_common=SimpleNamespace(CFG=CFG)):
        spec.loader.exec_module(module)
    return module


class ReferenceTests(unittest.TestCase):
    def test_configuration(self):
        self.assertEqual(set(config.DETECTORS), set(CFG["detectors"]))
        for name, spec in config.DETECTORS.items():
            self.assertEqual(spec.dimension, CFG["detectors"][name])
            self.assertEqual(spec.threshold, CFG["detector_d"][name])
            self.assertEqual(spec.start, CFG["expected_q"][name])
        self.assertEqual(list(config.ANCHORS), CFG["search_anchors"])
        self.assertEqual(list(config.SEEDS), CFG["seeds"])
        for key in ("batch_size", "max_epochs", "patience", "learning_rate",
                    "weight_decay", "supcon_max"):
            self.assertEqual(getattr(config, key.upper()), CFG[key])
        self.assertEqual(config.RAMP_EPOCHS, CFG["supcon_ramp_epochs"])
        self.assertEqual(config.TEMPERATURE, CFG["supcon_temperature"])

    def test_quality_search(self):
        old = reference(R37 / "scripts/crossing.py")
        starts = np.arange(8, 100)
        np.testing.assert_array_equal(quality.quality_grid(starts), old.qualities(starts))
        curves = np.random.default_rng(5).uniform(0, 0.3, (128, 99))
        curves[0] = 0.1
        curves[1] = 0
        curves[1, 99 - 88] = 0.5

        def measure(rows, q):
            return curves[rows, 99 - q]

        for detector in config.DETECTORS.values():
            d = detector.threshold
            found, grid = quality.select_qualities(len(curves), measure, detector)
            expected = old.bracket_search(len(curves), measure, d, CFG["search_anchors"])
            np.testing.assert_array_equal(found, expected)
            np.testing.assert_array_equal(grid, old.qualities(np.where(expected, expected, detector.start)))
            np.testing.assert_array_equal(quality.first_crossing(curves, d), old.first_crossing(curves, d))
        found, _ = quality.select_qualities(2, measure, config.DETECTORS["dda"])
        np.testing.assert_array_equal(found, [0, 0])

    def test_model_and_loss(self):
        old = reference(R21 / "scripts/selection.py")
        torch.manual_seed(17)
        legacy = old.AdaptiveConv(16, "fixed")
        torch.manual_seed(17)
        model = JPEGResponse(16)
        torch.testing.assert_close(model.state_dict(), legacy.state_dict(), rtol=0, atol=0)
        features = torch.randn(4, 9, 16)
        q = torch.from_numpy(quality.quality_grid([99, 34, 8, 93]))
        expected = legacy.classify(features[:, 0], features[:, 1:], 75 - q.long())
        actual = model(features, q)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for labels in (torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1])):
            relation = actual[1][:len(labels)]
            torch.testing.assert_close(
                training.supervised_contrast(relation, labels),
                old.supervised_contrast(relation, labels), rtol=0, atol=0
            )

    def test_adaptive_prediction(self):
        # 每档只查询一次，第一张在 Q60 越线，第二张回退到 Q34。
        queried = set()

        def encode(rows, q):
            for key in zip(rows, q):
                self.assertNotIn(key, queried)
                queried.add(key)
            logits = np.where((rows == 0) & (q <= 60), 1.0, 0.0)
            return logits, np.repeat(q[:, None], 4, axis=1)

        model = JPEGResponse(4)
        original = np.zeros((2, 4))
        scaler = SimpleNamespace(transform=lambda x: x / 100)
        scores, starts, grid = predict_batch(
            model, config.Detector(4, 0.1, 34), np.zeros(2), original, encode, scaler
        )
        np.testing.assert_array_equal(starts, [60, 0])
        np.testing.assert_array_equal(grid, quality.quality_grid([60, 34]))
        jpeg = np.repeat(grid[:, :, None], 4, axis=2)
        views = np.concatenate([original[:, None], jpeg], axis=1)
        expected, _ = model(torch.tensor(views / 100, dtype=torch.float32), torch.from_numpy(grid))
        np.testing.assert_array_equal(scores, expected.detach().numpy())

    def test_metrics(self):
        old = reference(R21 / "scripts/statistics_r21.py")
        y = np.array([0, 1, 1, 0, 1, 0])
        scores = np.array([0.0, 0.0, -1.0, 1.0, 2.0, -2.0])
        names = np.array(["A", "A", "B", "B", "B", "B"])
        report = metrics.by_generator(y, scores, names)
        self.assertEqual(report, old.cells(y, scores, names))
        self.assertEqual((report["A"]["TN"], report["A"]["FN"]), (1, 1))

    def test_training_rules(self):
        groups = [i // 2 for i in range(148)]
        batches = list(training.grouped_batches(np.arange(len(groups)), groups, np.random.default_rng(4)))
        self.assertEqual(sorted(sum(batches, [])), list(range(len(groups))))
        for batch in batches:
            self.assertEqual(len(batch), len({groups[i] for i in batch}))
        self.assertEqual([training.contrast_weight(e) for e in (1, 16, 31, 32)], [0, 0.05, 0.1, 0.1])
        state = training.ValidationSelection()
        report = dict(TN=3, TP=2, real_n=4, fake_n=4)
        self.assertTrue(state.update(report, 0.5))
        self.assertTrue(state.update(report, 0.4))
        for _ in range(config.PATIENCE - 1):
            self.assertFalse(state.update(report, 0.4))
        self.assertTrue(state.should_stop)
        self.assertTrue(state.update(dict(report, TP=3), 0.6))
        self.assertEqual(state.stale, 0)


if __name__ == "__main__":
    unittest.main()
