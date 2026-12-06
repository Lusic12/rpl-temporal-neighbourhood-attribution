import tempfile
import unittest
from pathlib import Path

import torch

from iotj_data import collate, make_split
from rpl_shift import LocalDeviationNet
from rpl_shift.model import deviation_tokens
from rpl_shift.train import macro_f1, parser, run
from tests.test_iotj_data import synthetic_pool


def call(model, b):
    return model(b.x, b.edge_index, b.edge_attr, edge_type=b.edge_type, x_seq=b.x_seq, seq_mask=b.seq_mask)


class Model(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.pool = synthetic_pool()
        self.batch = collate(make_split(self.pool, mode="topology", history=12).train[:16])

    def test_modes_name_the_three_levels(self):
        for mode, level in (("random", 1), ("temporal", 2), ("topology", 3)):
            a, b = make_split(self.pool, mode=mode), make_split(self.pool, level=level)
            self.assertEqual(a.fingerprint(), b.fingerprint())
            self.assertEqual(a.meta["mode"], mode)
        with self.assertRaises(ValueError):
            make_split(self.pool, mode="random", level=3)

    def test_every_variant_runs(self):
        for temporal in ("ssm", "gru", "none"):
            for relational in ("deviation", "concat", "none"):
                for flags in ({}, {"use_absolute": False, "count_channel": False}):
                    model = LocalDeviationNet(4, 3, temporal=temporal, relational=relational, **flags).eval()
                    out = call(model, self.batch)
                    self.assertEqual(out.shape, (self.batch.x.shape[0], 3))
                    self.assertTrue(torch.isfinite(out).all())

    def test_deviation_uses_the_past_only(self):
        x_seq, mask = self.batch.x_seq, self.batch.seq_mask
        _, dev = deviation_tokens(x_seq, mask)
        changed = x_seq.clone()
        changed[:, -1] += 5.0
        _, dev2 = deviation_tokens(changed, mask)
        self.assertTrue(torch.equal(dev[:, :-1], dev2[:, :-1]))
        first = mask.float().argmax(1)
        self.assertFalse(dev[torch.arange(len(first)), first].any())

    def test_a_shift_shared_by_the_network_cancels_without_absolute_inputs(self):
        shift = torch.tensor([3.0, -2.0, 7.0, 0.5])
        b = self.batch
        moved = (b.x + shift, b.edge_index, b.edge_attr)
        kw = dict(edge_type=b.edge_type, seq_mask=b.seq_mask)
        relative = LocalDeviationNet(4, 3, use_absolute=False).eval()
        self.assertTrue(torch.allclose(call(relative, b), relative(*moved, x_seq=b.x_seq + shift, **kw), atol=1e-4))
        absolute = LocalDeviationNet(4, 3, use_absolute=True).eval()
        self.assertFalse(torch.allclose(call(absolute, b), absolute(*moved, x_seq=b.x_seq + shift, **kw), atol=1e-4))

    def test_history_ignores_per_node_offsets_without_absolute_inputs(self):
        # Proposition 1(i) of the paper: h_v is unchanged by x_{v,t} -> x_{v,t} + a_v
        b = self.batch
        offsets = torch.randn(b.x_seq.shape[0], 1, b.x_seq.shape[2]) * 3.0
        for temporal in ("ssm", "gru"):
            model = LocalDeviationNet(4, 3, temporal=temporal, use_absolute=False).eval()
            self.assertTrue(torch.allclose(model.encode(b.x_seq, b.seq_mask),
                                           model.encode(b.x_seq + offsets, b.seq_mask), atol=1e-4))
            absolute = LocalDeviationNet(4, 3, temporal=temporal).eval()
            self.assertFalse(torch.allclose(absolute.encode(b.x_seq, b.seq_mask),
                                            absolute.encode(b.x_seq + offsets, b.seq_mask), atol=1e-4))

    def test_neighbours_matter_only_through_observed_edges(self):
        model = LocalDeviationNet(4, 3).eval()
        b = self.batch
        loops = b.edge_type == 1
        alone = model(b.x, b.edge_index[:, loops], None, edge_type=b.edge_type[loops], x_seq=b.x_seq, seq_mask=b.seq_mask)
        self.assertFalse(torch.allclose(call(model, b), alone, atol=1e-5))
        solo = LocalDeviationNet(4, 3, relational="none").eval()
        self.assertTrue(torch.equal(call(solo, b), solo(b.x, b.edge_index[:, loops], None, x_seq=b.x_seq, seq_mask=b.seq_mask)))

    def test_count_channel_sees_the_number_of_neighbours(self):
        x = torch.zeros(4, 4)
        x[1:] = 1.0
        seq, mask = x.unsqueeze(1), torch.ones(4, 1, dtype=torch.bool)
        loops = torch.arange(4).repeat(2, 1)
        one = torch.cat([torch.tensor([[1], [0]]), loops], dim=1)
        three = torch.cat([torch.tensor([[1, 2, 3], [0, 0, 0]]), loops], dim=1)
        types = lambda e: (e[0] == e[1]).long()
        for count, same in ((False, True), (True, False)):
            torch.manual_seed(1)
            m = LocalDeviationNet(4, 3, temporal="none", count_channel=count).eval()
            a = m(x, one, None, edge_type=types(one), x_seq=seq, seq_mask=mask)[0]
            b = m(x, three, None, edge_type=types(three), x_seq=seq, seq_mask=mask)[0]
            self.assertEqual(bool(torch.allclose(a, b, atol=1e-5)), same)

    def test_macro_f1_counts_absent_classes_as_zero(self):
        y, pred = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 0, 1, 0])
        f1, per_class = macro_f1(y, pred, 3)
        self.assertAlmostEqual(per_class[0], 0.8)
        self.assertEqual(per_class[2], 0.0)
        self.assertAlmostEqual(f1, (0.8 + 2 / 3) / 3)

    def test_training_run_writes_a_complete_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool_path = Path(tmp) / "pool.pt"
            pool = synthetic_pool(n_windows=20)
            pool.class_names = ["Normal", "a", "b"]
            pool.save(pool_path)
            args = parser().parse_args(["--pool", str(pool_path), "--mode", "topology", "--fold", "1", "--epochs", "2",
                                        "--history", "6", "--device", "cpu", "--out", str(Path(tmp) / "run"), "--quiet"])
            result = run(args)
            self.assertTrue((Path(tmp) / "run" / "metrics.json").exists())
        for key in ("commit", "split_fingerprint", "optimizer_seed", "val", "test", "test_late_slice", "extra"):
            self.assertIn(key, result)
        self.assertEqual(result["mode"], "topology")
        self.assertIn("false_alarm_rate", result["test"])
        self.assertEqual(sorted(result["extra"]), ["x9"])


class Baselines(unittest.TestCase):
    def test_table_rows_are_node_targets_with_newest_step_first(self):
        from rpl_shift.baselines import table
        split = make_split(synthetic_pool(), mode="temporal", history=4, edge_scope="self_only")
        x1, y = table(split.test, 1)
        x4, _ = table(split.test, 4)
        n = sum(g.num_nodes for g in split.test)
        self.assertEqual((x1.shape, x4.shape, y.shape), ((n, 4), (n, 16), (n,)))
        current = torch.cat([g.x for g in split.test]).numpy()
        self.assertTrue((x1 == current).all() and (x4[:, :4] == current).all())

    def test_xgboost_run_if_installed(self):
        try:
            import xgboost  # noqa: F401
        except ImportError:
            self.skipTest("xgboost is not installed here")
        from rpl_shift import baselines
        with tempfile.TemporaryDirectory() as tmp:
            pool = synthetic_pool(n_windows=20)
            pool.class_names = ["Normal", "a", "b"]
            pool.save(Path(tmp) / "pool.pt")
            for model in ("xgboost", "xgbrf"):
                args = baselines.parser().parse_args(["--pool", str(Path(tmp) / "pool.pt"), "--mode", "topology",
                                                      "--model", model, "--trees", "20", "--device", "cpu", "--lags", "3"])
                result = baselines.run(args)
                self.assertIn("test_late_slice", result)
                self.assertEqual(result["mode"], "topology")


class Architectures(unittest.TestCase):
    def test_every_architecture_trains_through_the_same_script(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = synthetic_pool(n_windows=20)
            pool.class_names = ["Normal", "a", "b"]
            pool.save(Path(tmp) / "pool.pt")
            for arch in ("local_deviation", "directional_gate", "gru", "mlp", "gcn", "gat", "gatv2", "sage"):
                args = parser().parse_args(["--pool", str(Path(tmp) / "pool.pt"), "--mode", "temporal", "--arch", arch,
                                            "--epochs", "1", "--history", "4", "--device", "cpu", "--quiet"])
                result = run(args)
                self.assertEqual(result["model"], arch)
                self.assertGreater(result["parameters"], 0)

    def test_directional_gate_port_keeps_the_original_size(self):
        from rpl_shift.directional_gate import TemporalRPLDirectionalGate
        self.assertEqual(TemporalRPLDirectionalGate(8, 10, 16, verbose=False).count_parameters(), 62936)


class Recipe(unittest.TestCase):
    def test_class_weights_respect_the_cap_and_average_one(self):
        from rpl_shift.recipe import class_balanced_weights
        w = class_balanced_weights(torch.tensor([200000.0, 500.0, 50.0]), 0.9999, 3.0)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=5)
        self.assertAlmostEqual(float(w.max() / w.min()), 3.0, places=4)

    def test_schedule_warms_up_then_decays_to_the_floor(self):
        from rpl_shift.recipe import warmup_cosine
        self.assertAlmostEqual(warmup_cosine(0, 120, 6, 0.05), 1 / 6)
        self.assertAlmostEqual(warmup_cosine(6, 120, 6, 0.05), 1.0)
        self.assertAlmostEqual(warmup_cosine(120, 120, 6, 0.05), 0.05)

    def test_both_recipes_train_and_record_which_one_ran(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = synthetic_pool(n_windows=20)
            pool.class_names = ["Normal", "a", "b"]
            pool.save(Path(tmp) / "pool.pt")
            for recipe, batch in (("original", 32), ("simple", 128)):
                args = parser().parse_args(["--pool", str(Path(tmp) / "pool.pt"), "--mode", "temporal", "--arch",
                                            "directional_gate", "--recipe", recipe, "--epochs", "2", "--history", "4",
                                            "--device", "cpu", "--quiet"])
                result = run(args)
                self.assertEqual(result["settings"]["recipe"], recipe)
                self.assertEqual(result["settings"]["batch_size"], batch)


class GraphBaselines(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.batch = collate(make_split(synthetic_pool(), mode="topology", history=1).train[:16])

    def test_each_baseline_runs_and_uses_neighbours(self):
        from rpl_shift.gnn_baselines import GNN_ARCHS, GNNBaseline
        b = self.batch
        loops = b.edge_index[0] == b.edge_index[1]
        for arch in GNN_ARCHS:
            m = GNNBaseline(arch, 4, 3).eval()
            out = m(b.x, b.edge_index)
            self.assertEqual(out.shape, (b.x.shape[0], 3))
            self.assertTrue(torch.isfinite(out).all())
            self.assertFalse(torch.allclose(out, m(b.x, b.edge_index[:, loops]), atol=1e-5), arch)

    def test_message_passing_stays_inside_each_graph(self):
        from rpl_shift.gnn_baselines import GNNBaseline
        b = self.batch
        first = b.batch == 0
        m = GNNBaseline("gatv2", 4, 3).eval()
        full = m(b.x, b.edge_index)
        x2 = b.x.clone()
        x2[~first] += 10.0
        self.assertTrue(torch.allclose(full[first], m(x2, b.edge_index)[first], atol=1e-5))

    def test_gcn_normalisation_on_a_tiny_graph(self):
        from rpl_shift.gnn_baselines import GCNLayer
        layer = GCNLayer(1, 1)
        with torch.no_grad():
            layer.lin.weight.fill_(1.0); layer.lin.bias.zero_()
        src, dst = torch.tensor([0, 1, 0, 1]), torch.tensor([1, 0, 0, 1])  # one edge both ways + loops
        out = layer(torch.tensor([[1.0], [3.0]]), src, dst)
        self.assertTrue(torch.allclose(out, torch.tensor([[2.0], [2.0]])))


if __name__ == "__main__":
    unittest.main()
