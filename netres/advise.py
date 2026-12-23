"""Which one or two new links would help a small network most."""

import numpy as np

from netres.attack import by_links_left, largest_piece, robustness
from netres.graph import Graph


def cut_off(graph, lost):
    """How many of the nodes that are left can't reach the largest piece when this one goes."""
    order = [lost, *(n for n in range(graph.size) if n != lost)]
    return graph.size - 1 - round(largest_piece(graph, order)[1] * graph.size)


def exposure(graph):
    """How many nodes one failure cuts off, for each node that could fail."""
    return np.array([cut_off(graph, n) for n in range(graph.size)])


def best_new_links(graph, count=3, most_nodes=120):
    """
    Adds links one at a time. Each is the one that leaves the fewest nodes cut off, summed over every single failure.
    When two are equal, the one that stands up better to a planned attack wins. Returns (link, nodes still cut off).
    """
    if graph.size > most_nodes:
        raise ValueError(f"trying every new link takes too long above {most_nodes} nodes")
    chosen = []
    for _ in range(count):
        have = set(graph.links)
        pairs = [(a, b) for a in range(graph.size) for b in range(a + 1, graph.size) if (a, b) not in have]
        if not pairs or exposure(graph).sum() == 0:
            break
        scores = {}
        for pair in pairs:
            wider = Graph(graph.size, [*graph.links, pair], graph.names)
            scores[pair] = exposure(wider).sum()
        least = min(scores.values())
        level = [pair for pair in pairs if scores[pair] == least]

        def stands_up(pair, graph=graph):
            wider = Graph(graph.size, [*graph.links, pair], graph.names)
            return robustness(largest_piece(wider, by_links_left(wider, np.random.default_rng(0))))

        best = max(level, key=stands_up)
        graph = Graph(graph.size, [*graph.links, best], graph.names)
        chosen.append((best, int(least)))
    return chosen
