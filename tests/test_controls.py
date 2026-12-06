import tempfile
import unittest
from pathlib import Path

import torch

from iotj_data import make_split
from iotj_data.loader import Graph
from rpl_shift import LocalDeviationNet
from rpl_shift.controls import neighbour_summary, rewire, rewire_edges
from rpl_shift.train import parser, run
from tests.test_iotj_data import synthetic_pool


def degrees(edge_index, edge_type, n):
    keep = edge_type == 0
    a, b = edge_index[0, keep], edge_index[1, keep]
    out = torch.bincount(a, minlength=n)
    inn = torch.bincount(b, minlength=n)
    return out, inn


def ring(n=12):
    """A ring plus chords, with self loops: enough room for swaps."""
    pairs = [(i, (i + 1) % n) for i in range(n)] + [(i, (i + 3) % n) for i in range(0, n, 2)]
    src = [a for a, _ in pairs] + list(range(n))
    dst = [b for _, b in pairs] + list(range(n))
    edge_index = torch.tensor([src, dst])
    edge_type = (edge_index[0] == edge_index[1]).long()
    return edge_index, edge_type


class Rewiring(unittest.TestCase):
    def test_degrees_are_kept_and_the_graph_stays_simple(self):
        n = 12
        edge_index, edge_type = ring(n)
        # make two relations two-way
        edge_index = torch.cat([edge_index, torch.tensor([[1, 4], [0, 3]])], dim=1)
        edge_type = (edge_index[0] == edge_index[1]).long()
        new = rewire_edges(edge_index, edge_type, n, torch.Generator().manual_seed(1))
        new_type = (new[0] == new[1]).long()
        self.assertEqual(new.shape, edge_index.shape)
        for before, after in zip(degrees(edge_index, edge_type, n), degrees(new, new_type, n)):
            self.assertTrue(torch.equal(before, after))
        obs = new[:, new_type == 0]
        self.assertEqual(sum(1 for a, b in obs.t().tolist() if (b, a) in set(map(tuple, obs.t().tolist()))), 4)
        self.assertFalse(bool((obs[0] == obs[1]).any()))
        self.assertEqual(len(set(map(tuple, obs.t().tolist()))), obs.shape[1])
        self.assertTrue(torch.equal(new[:, new_type == 1], edge_index[:, edge_type == 1]))
        before = {frozenset(p) for p in edge_index[:, edge_type == 0].t().tolist()}
        self.assertNotEqual(before, {frozenset(p) for p in obs.t().tolist()})

    def test_the_same_window_gets_the_same_random_graph(self):
        split = make_split(synthetic_pool(), mode="temporal", history=2)
        a, b = rewire(split.test, 42), rewire(split.test, 42)
        for g, h, orig in zip(a, b, split.test):
            self.assertTrue(torch.equal(g.edge_index, h.edge_index))
            self.assertTrue(torch.equal(g.x, orig.x) and torch.equal(g.y, orig.y))

    def test_permuting_keeps_the_structure_and_moves_it(self):
        from rpl_shift.controls import changed_fraction
        split = make_split(synthetic_pool(), mode="temporal", history=2)
        moved = rewire(split.test, 7, "permuted")
        for g, h in zip(split.test, moved):
            self.assertEqual(sorted(torch.bincount(g.edge_index[0], minlength=g.num_nodes).tolist()),
                             sorted(torch.bincount(h.edge_index[0], minlength=h.num_nodes).tolist()))
            self.assertTrue(torch.equal(g.edge_type.sort().values, h.edge_type.sort().values))
        self.assertEqual(changed_fraction(split.test, split.test), 0.0)
        self.assertGreater(changed_fraction(split.test, moved), 0.0)

    def test_training_with_rewired_edges_records_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            pool = synthetic_pool(n_windows=20)
            pool.class_names = ["Normal", "a", "b"]
            pool.save(Path(tmp) / "pool.pt")
            for arch, edges in (("local_deviation", "rewired"), ("gat", "permuted")):
                args = parser().parse_args(["--pool", str(Path(tmp) / "pool.pt"), "--mode", "topology", "--arch", arch,
                                            "--edges", edges, "--epochs", "1", "--history", "4",
                                            "--device", "cpu", "--quiet"])
                result = run(args)
                self.assertEqual(result["settings"]["edges"], edges)
                self.assertIsNotNone(result["test_relations_changed"])
                self.assertIn("test_late_slice", result)


class NeighbourSummary(unittest.TestCase):
    def test_values_on_a_path(self):
        # 0 - 1 - 2, node 3 isolated
        x = torch.tensor([[1.0], [4.0], [7.0], [9.0]])
        edge_index = torch.tensor([[0, 1, 0, 1, 2, 3], [1, 2, 0, 1, 2, 3]])
        edge_type = (edge_index[0] == edge_index[1]).long()
        g = Graph(x=x, edge_index=edge_index, edge_type=edge_type)
        s = neighbour_summary(g)  # mean, max, own - mean, degree
        expected = torch.tensor([[4.0, 4.0, -3.0, 1.0], [4.0, 7.0, 0.0, 2.0], [4.0, 4.0, 3.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        self.assertTrue(torch.allclose(s, expected))

    def test_tree_table_appends_the_summary(self):
        from rpl_shift.baselines import table
        split = make_split(synthetic_pool(), mode="temporal", history=4)
        x, _ = table(split.test, 2, neighbours=True)
        self.assertEqual(x.shape[1], 2 * 4 + 3 * 4 + 1)


class Factors(unittest.TestCase):
    def test_absolute_only_and_concat_variants_run(self):
        batch_split = make_split(synthetic_pool(), mode="topology", history=6)
        from iotj_data import collate
        b = collate(batch_split.train[:8])
        for kw in ({"use_deviation": False}, {"relational": "concat"}, {"use_absolute": False}):
            out = LocalDeviationNet(4, 3, **kw).eval()(b.x, b.edge_index, b.edge_attr, edge_type=b.edge_type,
                                                       x_seq=b.x_seq, seq_mask=b.seq_mask)
            self.assertEqual(out.shape, (b.x.shape[0], 3))
        with self.assertRaises(ValueError):
            LocalDeviationNet(4, 3, use_absolute=False, use_deviation=False)


if __name__ == "__main__":
    unittest.main()
