import json
import tempfile
import unittest
from collections import defaultdict, deque
from pathlib import Path

import torch

from iotj_data import LevelUnavailable, Pool, collate, late_slice, make_loaders, make_split
from iotj_data import splits
from iotj_data.loader import build_history
from iotj_data.scaler import PowerScaler

GROUP_MODE = {"mode": "group", "n_folds": 5, "shuffle": False, "name": "unseen layout"}
RUN_MODE = {"mode": "run", "val_fraction": 0.15, "name": "unseen layout"}


def synthetic_pool(n_groups=5, runs_per_group=3, n_windows=40, n_nodes=7, level3=GROUP_MODE,
                   extra_runs=1, seed=0, strata=("a", "b")):
    """Runs with randomly absent nodes, so histories have gaps."""
    rng = torch.Generator().manual_seed(seed)
    graphs = []

    def add(run, group, stratum, extra):
        for w in range(n_windows):
            present = torch.rand(n_nodes, generator=rng) > 0.25
            present[0] = True
            ids = torch.arange(1, n_nodes + 1)[present]
            n = int(ids.numel())
            src = torch.randint(0, n, (n,), generator=rng)
            dst = torch.randint(0, n, (n,), generator=rng)
            keep = src != dst
            loops = torch.arange(n)
            graphs.append({
                "run": run, "window": w * 3, "group": group, "stratum": stratum, "extra": extra,
                "x": torch.rand(n, 4, generator=rng) * torch.tensor([1.0, 50.0, 1000.0, 1.0]),
                "y": torch.randint(0, 3, (n,), generator=rng),
                "edge_index": torch.cat([torch.stack([src[keep], dst[keep]]), torch.stack([loops, loops])], dim=1),
                "edge_type": torch.cat([torch.zeros(int(keep.sum()), dtype=torch.long), torch.ones(n, dtype=torch.long)]),
                "node_ids": ids,
            })

    for g in range(n_groups):
        for r in range(runs_per_group):
            add(f"g{g}/run{r}", f"g{g}", strata[r % len(strata)], False)
    for r in range(extra_runs):
        add(f"x/run{r}", "x9", "a", True)
    return Pool.from_graphs("synthetic", graphs, class_names=["c0", "c1", "c2"],
                            feature_names=["f0", "f1", "f2", "f3"], edge_dim=10, level3=level3)


def reference_history(graphs, length):
    """The deque implementation used by the group's scripts."""
    out = {}
    history = defaultdict(lambda: deque(maxlen=length))
    for g in sorted(graphs, key=lambda q: (q.run, q.window)):
        seq = torch.zeros(g.num_nodes, length, g.x.shape[1])
        mask = torch.zeros(g.num_nodes, length, dtype=torch.bool)
        for row, nid in enumerate(g.node_ids.tolist()):
            values = history[(g.run, nid)]
            values.append(g.x[row].clone())
            seq[row, length - len(values):] = torch.stack(list(values))
            mask[row, length - len(values):] = True
        out[(g.run, g.window)] = (seq, mask)
    return out


class SplitRules(unittest.TestCase):
    def setUp(self):
        self.pool = synthetic_pool()
        self.cols = self.pool.index_columns()

    def by_run(self, parts):
        d = defaultdict(lambda: defaultdict(list))
        for i, p in enumerate(parts):
            if p:
                d[self.cols["runs"][i]][p].append(self.cols["windows"][i])
        return d

    def test_level1_and_2_share_population_and_sizes(self):
        p1, _ = splits.assign(level=1, **self.cols)
        p2, _ = splits.assign(level=2, **self.cols)
        self.assertEqual([p is None for p in p1], [p is None for p in p2])
        for run, d in self.by_run(p1).items():
            self.assertEqual([len(d[p]) for p in splits.PARTS], [28, 6, 6])
        for run, d in self.by_run(p2).items():
            self.assertEqual([len(d[p]) for p in splits.PARTS], [28, 6, 6])

    def test_level2_is_ordered_in_time(self):
        parts, _ = splits.assign(level=2, **self.cols)
        for run, d in self.by_run(parts).items():
            self.assertLess(max(d["train"]), min(d["val"]))
            self.assertLess(max(d["val"]), min(d["test"]))

    def test_level1_interleaves_and_depends_on_seed_only(self):
        a, _ = splits.assign(level=1, seed=42, **self.cols)
        b, _ = splits.assign(level=1, seed=42, **self.cols)
        c, _ = splits.assign(level=1, seed=7, **self.cols)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        d = self.by_run(a)["g0/run0"]
        self.assertGreater(max(d["train"]), min(d["test"]))

    def test_extra_graphs_are_never_split(self):
        for level in (1, 2, 3):
            parts, _ = splits.assign(level=level, level3=GROUP_MODE, **self.cols)
            for i, flag in enumerate(self.cols["extra"]):
                self.assertEqual(parts[i] is None, flag)

    def test_level3_group_rotation(self):
        tested = []
        for fold in range(5):
            parts, info = splits.assign(level=3, fold=fold, level3=GROUP_MODE, **self.cols)
            owner = defaultdict(set)
            for i, p in enumerate(parts):
                if p:
                    owner[self.cols["groups"][i]].add(p)
            self.assertTrue(all(len(v) == 1 for v in owner.values()))
            self.assertEqual(len(info["groups_by_part"]["train"]), 3)
            tested += info["groups_by_part"]["test"]
        self.assertEqual(sorted(tested), ["g0", "g1", "g2", "g3", "g4"])
        _, info = splits.assign(level=3, fold=4, level3=GROUP_MODE, **self.cols)
        self.assertEqual(info["groups_by_part"], {"train": ["g0", "g1", "g2"], "val": ["g3"], "test": ["g4"]})

    def test_level3_run_mode_holds_out_whole_runs(self):
        pool = synthetic_pool(n_groups=3, runs_per_group=8, n_windows=10, level3=RUN_MODE)
        cols = pool.index_columns()
        parts, info = splits.assign(level=3, fold=2, level3=RUN_MODE, **cols)
        run_parts = defaultdict(set)
        for i, p in enumerate(parts):
            if p:
                run_parts[cols["runs"][i]].add(p)
        self.assertTrue(all(len(v) == 1 for v in run_parts.values()))
        self.assertEqual(info["groups_by_part"]["test"], ["g2"])
        self.assertNotIn("g2", info["groups_by_part"]["train"] + info["groups_by_part"]["val"])
        self.assertEqual(len(info["val_runs"]), 4)  # one of four runs in each (group, stratum) cell

    def test_level3_unavailable_without_groups(self):
        with self.assertRaises(LevelUnavailable):
            splits.assign(level=3, level3=None, **self.cols)

    def test_only_groups_restricts_population(self):
        parts, info = splits.assign(level=2, only_groups=["g1"], **self.cols)
        used = {self.cols["groups"][i] for i, p in enumerate(parts) if p}
        self.assertEqual(used, {"g1"})

    def test_cut_by_targets_balances_a_thinning_run(self):
        runs, windows = ["r"] * 100, list(range(100))
        sizes = [50] * 20 + [1] * 80  # traffic collapses after window 19
        args = dict(runs=runs, windows=windows, groups=["g"] * 100, strata=[""] * 100, extra=[False] * 100)
        by_count, _ = splits.assign(level=2, **args)
        by_mass, info = splits.assign(level=2, cut_by="targets", sizes=sizes, **args)
        mass = lambda parts, name: sum(s for s, p in zip(sizes, parts) if p == name)
        self.assertEqual(mass(by_count, "test"), 15)
        self.assertEqual(info["cut_by"], "targets")
        total = sum(sizes)
        self.assertAlmostEqual(mass(by_mass, "train") / total, 0.70, delta=0.05)
        self.assertAlmostEqual(mass(by_mass, "test") / total, 0.15, delta=0.05)
        order = [windows[i] for i, p in enumerate(by_mass) if p == "train"]
        self.assertLess(max(order), min(windows[i] for i, p in enumerate(by_mass) if p == "val"))
        with self.assertRaises(ValueError):
            splits.assign(level=2, cut_by="targets", **args)

    def test_max_window_limits_levels_1_and_2(self):
        parts, info = splits.assign(level=2, max_window=60, **self.cols)
        used = [self.cols["windows"][i] for i, p in enumerate(parts) if p]
        self.assertEqual(max(used), 60)
        self.assertEqual(info["max_window"], 60)
        with self.assertRaises(ValueError):
            splits.assign(level=3, max_window=60, level3=GROUP_MODE, **self.cols)

    def test_validate_rejects_leaks(self):
        parts, _ = splits.assign(level=3, fold=0, level3=GROUP_MODE, **self.cols)
        i = parts.index("test")
        parts[i] = "train"
        with self.assertRaises(ValueError):
            splits.validate(parts, self.cols["runs"], self.cols["windows"], self.cols["groups"], 3)


class ScalerAndHistory(unittest.TestCase):
    def test_scaler_is_fitted_on_train_only(self):
        pool = synthetic_pool()
        a = make_split(pool, level=3, fold=0)
        test_rows = torch.cat([torch.arange(int(pool.node_ptr[g.pool_index]), int(pool.node_ptr[g.pool_index + 1]))
                               for g in a.test])
        x_backup = pool.x.clone()
        pool.x[test_rows] = pool.x[test_rows] * 100 + 5
        b = make_split(pool, level=3, fold=0)
        pool.x.copy_(x_backup)
        self.assertEqual(a.scaler.state_dict(), b.scaler.state_dict())
        for ga, gb in zip(a.train, b.train):
            self.assertTrue(torch.equal(ga.x, gb.x))
        train_x = torch.cat([g.x for g in a.train])
        self.assertTrue(torch.allclose(train_x.mean(0), torch.zeros(4), atol=1e-4))
        self.assertTrue(torch.allclose(train_x.std(0, unbiased=False), torch.ones(4), atol=1e-3))

    def test_scaler_leaves_binary_columns_linear(self):
        x = torch.rand(200, 3)
        x[:, 1] = (x[:, 1] > 0.5).float()
        scaler = PowerScaler().fit(x)
        self.assertEqual(scaler.lam[1], 1.0)

    def test_history_matches_deque_reference_in_both_scopes(self):
        pool = synthetic_pool()
        for level in (1, 2, 3):
            for scope in ("trace", "partition"):
                split = make_split(pool, level=level, history=5, history_scope=scope)
                if scope == "trace":
                    everything = split.train + split.val + split.test + sum(split.extra.values(), [])
                    refs = [reference_history(everything, 5)]
                    targets = [everything]
                else:
                    targets = [split.train, split.val, split.test]
                    refs = [reference_history(part, 5) for part in targets]
                for graphs, ref in zip(targets, refs):
                    for g in graphs:
                        seq, mask = ref[(g.run, g.window)]
                        self.assertTrue(torch.equal(g.seq_mask, mask), (level, scope))
                        self.assertTrue(torch.equal(g.x_seq, seq), (level, scope))

    def test_history_is_causal(self):
        pool = synthetic_pool(n_groups=1, runs_per_group=1, extra_runs=0, level3=None)
        gon = pool.graph_of_node()
        args = (pool.node_ids, pool.run_idx[gon], pool.window[gon], torch.zeros(pool.num_nodes, dtype=torch.long), 6)
        seq_a, _ = build_history(pool.x, *args)
        future = pool.window[gon] > 60
        x2 = pool.x.clone()
        x2[future] = -1.0
        seq_b, _ = build_history(x2, *args)
        self.assertTrue(torch.equal(seq_a[~future], seq_b[~future]))
        self.assertTrue(torch.equal(seq_a[:, -1], pool.x))

    def test_trace_scope_keeps_true_neighbours_at_level1(self):
        """At level 1 a test window's history must be its real preceding windows."""
        pool = synthetic_pool(n_groups=1, runs_per_group=1, extra_runs=0, level3=None, n_nodes=1)
        gon = pool.graph_of_node()
        w = pool.window[gon].float().unsqueeze(1)
        parts, _ = splits.assign(level=1, **pool.index_columns())
        code = torch.tensor([{"train": 0, "val": 1, "test": 2}[p] for p in parts])
        zero = torch.zeros(pool.num_nodes, dtype=torch.long)
        common = (pool.node_ids, pool.run_idx[gon], pool.window[gon])
        trace, _ = build_history(w, *common, zero, 4)
        part, mask = build_history(w, *common, code[gon], 4)
        full = mask.all(1) & (code[gon] == 2)
        span_trace = (trace[full, -1, 0] - trace[full, 0, 0]).mean()
        span_part = (part[full, -1, 0] - part[full, 0, 0]).mean()
        self.assertEqual(float(span_trace), 9.0)  # 3 steps of 3 time units
        self.assertGreater(float(span_part), 3 * float(span_trace))


class Loading(unittest.TestCase):
    def setUp(self):
        self.pool = synthetic_pool()

    def test_parts_are_disjoint_and_complete(self):
        for level in (1, 2, 3):
            split = make_split(self.pool, level=level)
            ids = [(g.run, g.window) for part in split.parts().values() for g in part]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual(len(ids), int((~self.pool.extra).sum()))
            self.assertEqual(sum(len(v) for v in split.extra.values()), int(self.pool.extra.sum()))
            self.assertIn("level", split.summary())

    def test_collate_offsets_edges(self):
        split = make_split(self.pool, level=2)
        graphs = split.train[:4]
        batch = collate(graphs)
        self.assertEqual(batch.num_graphs, 4)
        self.assertEqual(batch.x.shape[0], sum(g.num_nodes for g in graphs))
        self.assertEqual(batch.x_seq.shape, (batch.x.shape[0], 8, 4))
        self.assertEqual(batch.edge_attr.shape, (batch.edge_index.shape[1], 10))
        self.assertFalse(batch.edge_attr.any())
        self.assertTrue(torch.equal(batch.batch[batch.edge_index[0]], batch.batch[batch.edge_index[1]]))
        start = int(batch.ptr[2])
        local = batch.edge_index[:, batch.batch[batch.edge_index[0]] == 2] - start
        self.assertTrue(torch.equal(local, graphs[2].edge_index))

    def test_self_only_keeps_one_loop_per_node(self):
        split = make_split(self.pool, level=2, edge_scope="self_only")
        for g in split.test[:10]:
            self.assertEqual(g.edge_index.shape[1], g.num_nodes)
            self.assertTrue(bool((g.edge_type == 1).all()))

    def test_loaders_cover_every_graph_once(self):
        split = make_split(self.pool, level=1)
        train, val, test = make_loaders(split, batch_size=16, seed=3)
        self.assertEqual(sum(b.num_graphs for b in train), len(split.train))
        self.assertEqual(sum(b.num_graphs for b in test), len(split.test))
        first = [b.window.tolist() for b in make_loaders(split, batch_size=16, seed=3)[0]]
        again = [b.window.tolist() for b in make_loaders(split, batch_size=16, seed=3)[0]]
        self.assertEqual(first, again)

    def test_late_slice_matches_level2_test_windows(self):
        l3 = make_split(self.pool, level=3, fold=4)
        l2 = make_split(self.pool, level=2)
        late = late_slice(l3.test, self.pool)
        expected = {(g.run, g.window) for g in l2.test if g.group == "g4"}
        self.assertEqual({(g.run, g.window) for g in late}, expected)

    def test_pool_round_trip_and_legacy(self):
        graphs = []
        pool = self.pool
        legacy = {}
        cols = pool.index_columns()
        for i in range(pool.num_graphs):
            a, b = int(pool.node_ptr[i]), int(pool.node_ptr[i + 1])
            ea, eb = int(pool.edge_ptr[i]), int(pool.edge_ptr[i + 1])
            graphs.append({"run": cols["runs"][i], "window": cols["windows"][i], "group": cols["groups"][i],
                           "stratum": cols["strata"][i], "extra": cols["extra"][i], "x": pool.x[a:b],
                           "y": pool.y[a:b], "edge_index": pool.edge_index[:, ea:eb],
                           "edge_type": pool.edge_type[ea:eb], "node_ids": pool.node_ids[a:b]})
            if cols["groups"][i] == "g0":
                legacy[(cols["runs"][i], cols["windows"][i])] = ("train", "val", "test")[i % 3]
        rebuilt = Pool.from_graphs("synthetic", graphs, class_names=pool.class_names,
                                   feature_names=pool.feature_names, edge_dim=10,
                                   level3=GROUP_MODE, legacy={"tier9_demo": legacy})
        with tempfile.TemporaryDirectory() as tmp:
            rebuilt.save(Path(tmp) / "pool.pt")
            loaded = Pool.load(Path(tmp) / "pool.pt")
        self.assertTrue(torch.equal(loaded.x, pool.x))
        self.assertTrue(torch.equal(loaded.edge_index, pool.edge_index))
        self.assertEqual(loaded.runs, pool.runs)
        split = make_split(loaded, legacy="tier9_demo")
        self.assertEqual({g.group for g in split.train + split.val + split.test}, {"g0"})
        self.assertEqual(len(split.train) + len(split.val) + len(split.test), len(legacy))

    def test_manifest_is_json_and_fingerprint_tracks_the_assignment(self):
        a = make_split(self.pool, level=3, fold=1)
        again = make_split(self.pool, level=3, fold=1, history=4, edge_scope="self_only")
        other = make_split(self.pool, level=3, fold=2)
        self.assertEqual(a.fingerprint(), again.fingerprint())  # same samples, other inputs
        self.assertNotEqual(a.fingerprint(), other.fingerprint())
        self.assertEqual(a.meta["split_fingerprint"], a.fingerprint())
        manifest = json.loads(json.dumps(a.manifest()))
        self.assertEqual(len(manifest["sample_ids_by_split"]["test"]), len(a.test))
        self.assertNotEqual(make_split(self.pool, level=1, seed=1).fingerprint(),
                            make_split(self.pool, level=1, seed=2).fingerprint())

    def test_pool_rejects_non_canonical_edges(self):
        pool = synthetic_pool(n_groups=1, runs_per_group=1, extra_runs=0, level3=None)
        pool.edge_type[pool.edge_type == 1] = 2
        with self.assertRaises(ValueError):
            pool.check()


if __name__ == "__main__":
    unittest.main()
