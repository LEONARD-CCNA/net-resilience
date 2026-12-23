"""The command line."""

import argparse
import sys
from pathlib import Path

import numpy as np

from netres import advise, attack, measure, spread
from netres.graph import random_graph, read_graph, scale_free_graph, small_world_graph, write_graph


def parser():
    top = argparse.ArgumentParser(
        prog="netres", description="Takes networks apart, by accident and on purpose, to see what holds them together."
    )
    commands = top.add_subparsers(dest="command", required=True)

    compare = commands.add_parser("compare", help="set three kinds of network against failures and attacks")
    compare.add_argument("--chart", type=Path, metavar="FILE", help="draw it, as .png or .svg")
    news = commands.add_parser("spread", help="see how far news, or a fault, gets in each kind of network")
    news.add_argument("--chart", type=Path, metavar="FILE")
    for command in (compare, news):
        command.add_argument("--nodes", type=whole(10, 20_000), default=1000)
        command.add_argument("--links", type=whole(1, 50), default=4, help="average links for each node, an even number (default: 4)")
        command.add_argument("--runs", type=whole(1, 1000), default=10, help="how many networks of each kind (default: 10)")
        command.add_argument("--seed", type=whole(0, 2**31), default=1)

    test = commands.add_parser("test", help="find the weak points of your own network, from a CSV file of links")
    test.add_argument("file", type=Path)
    test.add_argument("--chart", type=Path, metavar="FILE")
    test.add_argument("--add", type=whole(0, 20), default=3, metavar="N", help="suggest N new links (default: 3)")
    harden = commands.add_parser(
        "harden", help="rewire a network so that it survives attacks better, with the same number of links at every node"
    )
    harden.add_argument("file", type=Path)
    harden.add_argument("out", type=Path)
    harden.add_argument("--tries", type=whole(1, 10**6), default=3000)
    harden.add_argument("--seed", type=whole(0, 2**31), default=1)
    return top


def whole(least, most):
    def read(text):
        value = int(text)
        if not least <= value <= most:
            raise argparse.ArgumentTypeError(f"choose a whole number from {least} to {most}")
        return value

    return read


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        {"compare": compare, "spread": spread_news, "test": test, "harden": harden}[args.command](args)
    except (OSError, ValueError) as e:
        print(f"{e.filename}: {e.strerror}" if isinstance(e, OSError) else e, file=sys.stderr)
        return 1
    return 0


def three_kinds(args, rng):
    if args.links % 2:
        raise ValueError("--links has to be even, because two kinds of network add links in pairs")
    each = args.links // 2
    return {
        "Random": [random_graph(args.nodes, args.nodes * each, rng) for _ in range(args.runs)],
        "Scale-free": [scale_free_graph(args.nodes, each, rng) for _ in range(args.runs)],
        "Small world": [small_world_graph(args.nodes, each, 0.1, rng) for _ in range(args.runs)],
    }


def rows(*lines):
    widths = [max(len(str(line[c])) for line in lines) for c in range(len(lines[0]))]
    for line in lines:
        print("  ".join(str(cell).ljust(widths[c]) if c == 0 else str(cell).rjust(widths[c]) for c, cell in enumerate(line)).rstrip())


def compare(args):
    rng = np.random.default_rng(args.seed)
    kinds = three_kinds(args, rng)
    shape = []
    for name, graphs in kinds.items():
        some = graphs[:3]  # these settle quickly, and finding them is slow
        shape.append(
            [
                name,
                f"{np.mean([g.degrees.max() for g in graphs]):.0f}",
                f"{np.mean([measure.clustering(g) for g in some]):.3f}",
                f"{np.mean([measure.path_length(g, rng) for g in some]):.1f}",
            ]
        )
    print(f"{args.runs} networks of each kind, with {args.nodes} nodes and about {args.links} links at each\n")
    rows(["", "most links", "clustering", "steps apart"], *shape)

    curves = {name: {plan: attack.average_curve(graphs, plan, rng) for plan in attack.PLANS} for name, graphs in kinds.items()}
    print("\nNodes that have to go before the largest piece holds fewer than 5%\n")
    rows(
        ["", *attack.PLANS, "chance, in theory"],
        *(
            [
                name,
                *(f"{attack.breaking_point(c):.0%}" for c in by_plan.values()),
                f"{np.mean([attack.expected_breaking_point(g) for g in kinds[name]]):.0%}",
            ]
            for name, by_plan in curves.items()
        ),
    )
    draw(args.chart, lambda charts: charts.attack_chart(args.chart, curves))


def spread_news(args):
    rng = np.random.default_rng(args.seed)
    chances = [i / 10 for i in range(11)]
    kinds = three_kinds(args, rng)
    reaches = {name: [np.mean([spread.average_reach(g, c, rng, 40) for g in graphs]) for c in chances] for name, graphs in kinds.items()}
    print("Nodes that hear it, starting from one at random\n")
    rows(
        ["chance to pass it on", *(f"{c:.0%}" for c in chances)],
        *([name, *(f"{r:.0%}" for r in shares)] for name, shares in reaches.items()),
    )
    print("\nStarting from the best connected node instead, with a 20% chance\n")
    rows(*([name, f"{np.mean([spread.average_reach(g, 0.2, rng, 40, hub=True) for g in graphs]):.0%}"] for name, graphs in kinds.items()))
    print("\nIt can catch on, in theory, above\n")
    rows(*([name, f"{np.mean([spread.chance_to_catch_on(g) for g in graphs]):.0%}"] for name, graphs in kinds.items()))
    draw(args.chart, lambda charts: charts.spread_chart(args.chart, chances, reaches))


def test(args):
    graph = read_graph(args.file)
    rng = np.random.default_rng(1)
    names = graph.names
    pieces = largest = 0
    unseen = set(range(graph.size))
    while unseen:
        piece = {n for n, d in enumerate(graph.distances(min(unseen))) if d >= 0}
        unseen -= piece
        pieces += 1
        largest = max(largest, len(piece))
    print(f"{graph.size} nodes and {len(graph.links)} links" + (f", in {pieces} pieces. The largest has {largest}." if pieces > 1 else "."))

    if pieces == 1:
        lost = advise.exposure(graph)
        worst = [n for n in np.argsort(-lost, kind="stable") if lost[n] > 0]
        print("\nIf one goes, these cut others off:" if worst else "\nNo single node cuts others off.")
        rows(*([f"  {names[n]}", f"{lost[n]} cut off"] for n in worst[:10])) if worst else None
        if len(worst) > 10:
            print(f"  and {len(worst) - 10} more")
        _, bridges = measure.weak_points(graph)
        if bridges:
            print(
                f"\n{len(bridges)} links have no way round: "
                + ", ".join(f"{names[a]} - {names[b]}" for a, b in bridges[:12])
                + (", ..." if len(bridges) > 12 else "")
            )
        if worst and args.add:
            print(f"\nNew links that would help most (nodes cut off, summed over every single failure: {lost.sum()} now)")
            rows(*([f"  {names[a]} - {names[b]}", f"{left} left"] for (a, b), left in advise.best_new_links(graph, args.add)))

    curves = {plan: attack.average_curve([graph], plan, rng, runs=200) for plan in attack.PLANS}
    print("\nNodes that have to go before the largest piece holds fewer than half")
    rows(*([f"  by {plan}", f"{round(attack.breaking_point(c, 0.5) * graph.size)} of {graph.size}"] for plan, c in curves.items()))
    draw(args.chart, lambda charts: charts.attack_chart(args.chart, {args.file.stem: curves}))


def harden(args):
    graph = read_graph(args.file)
    better = attack.harden(graph, np.random.default_rng(args.seed), args.tries)

    def score(g):
        return attack.robustness(attack.largest_piece(g, attack.by_links_left(g, np.random.default_rng(0))))

    write_graph(args.out, better)
    moved = len(set(better.links) - set(graph.links))
    print(
        f"Moved {moved} of {len(graph.links)} links. Robustness against an attack on the hubs went from {score(graph):.2f} to {score(better):.2f}, where 0.5 is the most there can be."
    )


def draw(path, how):
    if path:
        from netres import charts

        how(charts)
        print(f"\nDrew {path}.")
