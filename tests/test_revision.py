import tempfile
import unittest
from pathlib import Path

import torch
from iotj_data import make_split
from rpl_shift.baselines import table
from rpl_shift.controls import rewire
from rpl_shift.evaluation import drop_features, evaluate
from rpl_shift.gnn_baselines import GNNBaseline, LaggedGraphSAGE
from tests.test_iotj_data import synthetic_pool


class Revision(unittest.TestCase):
    def test_lagged_sage_l1_is_exact_snapshot_control(self):
        torch.manual_seed(4)
        snapshot = GNNBaseline("sage", 4, 3, dropout=0).eval()
        torch.manual_seed(4)
        lagged = LaggedGraphSAGE(4, 3, history=1, dropout=0).eval()
        g = make_split(synthetic_pool(), mode="temporal", history=1).test[0]
        torch.testing.assert_close(snapshot(g.x, g.edge_index),
                                   lagged(g.x, g.edge_index, x_seq=g.x_seq, seq_mask=g.seq_mask))

    def test_dropped_feature_absent_from_current_and_history(self):
        pool = synthetic_pool()
        removed = pool.feature_names[1]
        drop_features(pool, [removed])
        self.assertNotIn(removed, pool.feature_names)
        split = make_split(pool, mode="temporal", history=8)
        self.assertEqual(split.test[0].x.shape[1], 3)
        self.assertEqual(split.test[0].x_seq.shape[2], 3)
        with self.assertRaises(ValueError):
            drop_features(pool, [removed])

    def test_rewired_tree_recomputes_summaries_and_preserves_own_lags(self):
        split = make_split(synthetic_pool(), mode="temporal", history=8)
        moved = rewire(split.test, 42, "permuted")
        a, ya = table(split.test, 8, True)
        b, yb = table(moved, 8, True)
        self.assertTrue((a[:, :32] == b[:, :32]).all())
        self.assertTrue((ya == yb).all())
        self.assertFalse((a[:, 32:] == b[:, 32:]).all())

    def test_evaluation_checks_targets_and_saves_probabilities(self):
        split = make_split(synthetic_pool(), mode="temporal", history=1)
        gs = split.test
        y = torch.cat([g.y for g in gs])
        prob = torch.nn.functional.one_hot(y, 3).float()
        with tempfile.TemporaryDirectory() as tmp:
            result = evaluate(gs, y, prob, ["Normal", "A", "B"], 0, .5, Path(tmp)/"pred.npz")
            self.assertEqual(result["macro_f1"], 1)
            self.assertEqual(result["attack_ap"], 1)
            self.assertEqual(result["false_alarm_rate"], 0)
            with self.assertRaises(AssertionError):
                evaluate(gs, (y+1)%3, prob, ["Normal", "A", "B"], 0, .5)


if __name__ == "__main__":
    unittest.main()
