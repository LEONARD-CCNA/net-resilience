import contextlib
import io
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np

from netres import advise, attack, cli, measure, spread
from netres.graph import Graph, random_graph, read_graph, scale_free_graph, small_world_graph

SAMPLE = Path(__file__).parent.parent / "sample" / "fibre.csv"


def ring(n):
    return Graph(n, [(i, (i + 1) % n) for i in range(n)])


def star(n):
    return Graph(n, [(0, i) for i in range(1, n)])


def chain(n):
    return Graph(n, [(i, i + 1) for i in range(n - 1)])


def slow_largest(graph, gone):
    """The plain way: search what is left from every node."""
    left = set(range(graph.size)) - set(gone)
    best = 0
    while left:
        piece, edge = set(), [left.pop()]
        while edge:
            node = edge.pop()
            piece.add(node)
            for other in graph.near[node]:
                if other in left:
                    left.remove(other)
                    edge.append(other)
        best = max(best, len(piece))
    return best


def small_graphs():
    for seed in range(30):
        rng = np.random.default_rng(seed)
        yield random_graph(24, 10 + seed, rng), rng


class GrowingTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_sizes(self):
        self.assertEqual(300, len(random_graph(200, 300, self.rng).links))
        free = scale_free_graph(200, 3, self.rng)
        self.assertEqual(6 + 196 * 3, len(free.links))
        self.assertGreaterEqual(free.degrees.min(), 3)
        self.assertEqual(400, len(small_world_graph(200, 2, 0.3, self.rng).links))

    def test_hubs_grow_only_in_a_scale_free_network(self):
        self.assertGreater(scale_free_graph(2000, 2, self.rng).degrees.max(), 60)
        self.assertLess(random_graph(2000, 4000, self.rng).degrees.max(), 20)
        # The share of nodes with k links or more falls as 1/k², where a random network's falls off a cliff.
        degrees = np.concatenate([scale_free_graph(3000, 2, self.rng).degrees for _ in range(5)])
        ratio = (degrees >= 8).mean() / (degrees >= 16).mean()
        self.assertAlmostEqual(4, ratio, delta=0.8)

    def test_a_few_shortcuts_close_the_ring(self):
        before, after = small_world_graph(600, 3, 0, self.rng), small_world_graph(600, 3, 0.05, self.rng)
        self.assertAlmostEqual(0.6, measure.clustering(before))
        self.assertGreater(measure.clustering(after), 0.45)
        self.assertLess(measure.path_length(after, self.rng), measure.path_length(before, self.rng) / 4)

    def test_impossible_wishes(self):
        for wish in (
            lambda: random_graph(4, 7, self.rng),
            lambda: scale_free_graph(3, 3, self.rng),
            lambda: small_world_graph(6, 3, 0, self.rng),
        ):
            self.assertRaises(ValueError, wish)


class MeasureTest(unittest.TestCase):
    def test_small_shapes(self):
        triangle = Graph(4, [(0, 1), (1, 2), (0, 2), (2, 3)])
        self.assertAlmostEqual((1 + 1 + 1 / 3) / 4, measure.clustering(triangle))
        self.assertAlmostEqual(4 / 3, measure.path_length(triangle, None))
        np.testing.assert_allclose([0, 0, 2, 0], measure.betweenness(triangle))
        np.testing.assert_allclose([0, 3, 4, 3, 0], measure.betweenness(chain(5)))
        np.testing.assert_allclose([0.5] * 4, measure.betweenness(ring(4)))

    def test_betweenness_by_counting_every_path(self):
        for graph, _ in itertools.islice(small_graphs(), 8):
            expected = np.zeros(graph.size)
            for a, b in itertools.combinations(range(graph.size), 2):
                away = graph.distances(b)
                if away[a] < 0:
                    continue
                paths = [[a]]
                for _ in range(away[a]):
                    paths = [[*p, n] for p in paths for n in graph.near[p[-1]] if away[n] == away[p[-1]] - 1]
                for path in paths:
                    expected[path[1:-1]] += 1 / len(paths)
            np.testing.assert_allclose(expected, measure.betweenness(graph), atol=1e-9)

    def test_weak_points_by_taking_each_part_out(self):
        def pieces(graph, gone=()):
            left = [n for n in range(graph.size) if n not in gone]
            return len(
                {
                    frozenset(n for n in left if inside.distances(m)[n] >= 0)
                    for inside in [Graph(graph.size, [k for k in graph.links if not set(k) & set(gone)])]
                    for m in left
                }
            )

        for graph, _ in small_graphs():
            nodes, links = measure.weak_points(graph)
            alone = {n for n in range(graph.size) if not graph.near[n]}
            self.assertEqual([n for n in range(graph.size) if n not in alone and pieces(graph, [n]) > pieces(graph)], nodes)
            self.assertEqual(
                [k for k in graph.links if pieces(Graph(graph.size, [m for m in graph.links if m != k])) > pieces(graph)], links
            )

    def test_a_long_chain_does_not_run_out_of_stack(self):
        nodes, links = measure.weak_points(chain(5000))
        self.assertEqual((4998, 4999), (len(nodes), len(links)))


class AttackTest(unittest.TestCase):
    def test_the_quick_way_gives_what_the_plain_way_gives(self):
        for graph, rng in small_graphs():
            for plan in attack.PLANS.values():
                order = plan(graph, rng)
                self.assertEqual(list(range(graph.size)), sorted(order))
                curve = attack.largest_piece(graph, order)
                self.assertEqual([slow_largest(graph, order[:i]) for i in range(graph.size + 1)], [round(s * graph.size) for s in curve])

    def test_most_links_left_looks_again_after_every_hit(self):
        for graph, rng in small_graphs():
            gone = set()
            for node in attack.by_links_left(graph, rng):
                left = {n: sum(m not in gone for m in graph.near[n]) for n in range(graph.size) if n not in gone}
                self.assertEqual(max(left.values()), left[node])
                gone.add(node)

    def test_a_star_dies_with_its_centre(self):
        rng = np.random.default_rng(1)
        curve = attack.largest_piece(star(50), attack.by_links(star(50), rng))
        self.assertEqual((1, 1 / 50), (curve[0], curve[1]))
        self.assertLess(attack.robustness(curve), 0.03)
        self.assertEqual(1 / 50, attack.breaking_point(curve))
        everyone = Graph(30, itertools.combinations(range(30), 2))
        self.assertAlmostEqual(0.5, attack.robustness(attack.largest_piece(everyone, attack.by_links(everyone, rng))), delta=0.02)

    def test_random_failures_follow_the_theory(self):
        rng = np.random.default_rng(2)
        graph = random_graph(8000, 12000, rng)  # 3 links each, so it should come apart when 2 in 3 have gone
        self.assertAlmostEqual(2 / 3, attack.expected_breaking_point(graph), delta=0.02)
        curve = attack.average_curve([graph], "chance", rng, runs=3)
        self.assertGreater(curve[int(0.55 * 8000)], 0.15)
        self.assertLess(curve[int(0.72 * 8000)], 0.02)
        # Without failures, the largest piece holds a share s of the nodes, where s = 1 - exp(-3s).
        self.assertAlmostEqual(0.9405, curve[0], delta=0.01)

    def test_the_known_result(self):
        """Albert, Jeong and Barabási (2000): scale-free networks shrug off failures and fall to an attack."""
        rng = np.random.default_rng(3)
        free, plain = scale_free_graph(1500, 2, rng), random_graph(1500, 3000, rng)
        points = {
            (name, plan): attack.breaking_point(attack.average_curve([g], plan, rng, 3))
            for name, g in (("free", free), ("plain", plain))
            for plan in ("chance", "most links")
        }
        self.assertGreater(points["free", "chance"], points["plain", "chance"])
        self.assertLess(points["free", "most links"], 0.6 * points["plain", "most links"])

    def test_hardening_keeps_every_node_as_it_was(self):
        graph = read_graph(SAMPLE)
        better = attack.harden(graph, np.random.default_rng(5), 400)
        self.assertEqual(graph.degrees.tolist(), better.degrees.tolist())
        self.assertEqual((len(graph.links), graph.names), (len(better.links), better.names))

        def score(g):
            return attack.robustness(attack.largest_piece(g, attack.by_links_left(g, np.random.default_rng(0))))

        self.assertGreater(score(better), 1.3 * score(graph))


class SpreadTest(unittest.TestCase):
    def test_certain_and_impossible(self):
        rng = np.random.default_rng(1)
        two_rings = Graph(12, [*ring(5).links, *((a + 5, b + 5) for a, b in ring(7).links)])
        self.assertEqual(5, spread.reach(two_rings, [2], 1, rng))
        self.assertEqual(1, spread.reach(two_rings, [2], 0, rng))

    def test_along_a_chain_it_dies_out_as_it_should(self):
        rng = np.random.default_rng(1)
        heard = np.mean([spread.reach(chain(60), [0], 0.5, rng) for _ in range(4000)])
        self.assertAlmostEqual(2, heard, delta=0.08)  # 1 + 1/2 + 1/4 + ...

    def test_where_it_catches_on(self):
        rng = np.random.default_rng(6)
        graph = random_graph(4000, 8000, rng)
        edge = spread.chance_to_catch_on(graph)
        self.assertAlmostEqual(0.25, edge, delta=0.02)
        self.assertLess(spread.average_reach(graph, 0.5 * edge, rng, 60), 0.01)
        self.assertGreater(spread.average_reach(graph, 2 * edge, rng, 60), 0.4)


class AdviceTest(unittest.TestCase):
    def test_closes_a_chain(self):
        ((link, left),) = advise.best_new_links(chain(7), 1)
        self.assertEqual(((0, 6), 0), (link, left))
        self.assertEqual([], advise.best_new_links(ring(5), 2))
        self.assertEqual([0, 1, 2, 1, 0], advise.exposure(chain(5)).tolist())


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_it(self, *args):
        out, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(errors):
            code = cli.main([str(a) for a in args])
        return code, out.getvalue() + errors.getvalue()

    def test_the_sample(self):
        code, text = self.run_it("test", SAMPLE, "--chart", self.folder / "c.png", "--add", 1)
        self.assertEqual(0, code)
        self.assertIn("39 nodes and 52 links.", text)
        self.assertRegex(text, r"Nairobi +9 cut off")
        self.assertIn("Kitale - Lodwar", text)
        self.assertGreater((self.folder / "c.png").stat().st_size, 10_000)
        self.assertEqual(0, self.run_it("harden", SAMPLE, self.folder / "better.csv", "--tries", 100)[0])
        self.assertEqual(sorted(read_graph(SAMPLE).names), sorted(read_graph(self.folder / "better.csv").names))

    def test_comparing(self):
        code, text = self.run_it("compare", "--nodes", 60, "--runs", 2, "--chart", self.folder / "a.svg")
        self.assertEqual(0, code)
        self.assertIn("Scale-free", text)
        self.assertEqual(text.split("\n\nDrew")[0], self.run_it("compare", "--nodes", 60, "--runs", 2)[1].rstrip())
        self.assertEqual(0, self.run_it("spread", "--nodes", 60, "--runs", 2)[0])

    def test_mistakes(self):
        bad = self.folder / "bad.csv"
        bad.write_text("from,to\nA,B\nC\n")
        self.assertEqual((1, f"{bad}, line 3: a link needs two names\n"), self.run_it("test", bad))
        self.assertEqual(1, self.run_it("test", self.folder / "none.csv")[0])
        self.assertEqual(
            (1, "--links has to be even, because two kinds of network add links in pairs\n"), self.run_it("compare", "--links", 3)
        )
        two = self.folder / "two.csv"
        two.write_text("from,to\nA,B\nC,D\nD,E\n")
        self.assertIn("5 nodes and 3 links, in 2 pieces. The largest has 3.", self.run_it("test", two)[1])
