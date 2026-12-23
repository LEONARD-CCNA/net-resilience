"""Takes a network apart one node at a time, and watches the largest piece that still hangs together."""

import heapq

import numpy as np

from netres.measure import betweenness


def by_chance(graph, rng):
    return [int(n) for n in rng.permutation(graph.size)]


def by_links(graph, rng):
    """The best connected node first, from a list drawn up before the attack. Ties fall at random."""
    ties = rng.permutation(graph.size)
    return [int(n) for n in np.lexsort((ties, -graph.degrees))]


def by_links_left(graph, rng):
    """The node with the most links left, looked up again after every hit."""
    ties = rng.permutation(graph.size)
    left = graph.degrees.tolist()
    heap = [(-left[n], int(ties[n]), n) for n in range(graph.size)]
    heapq.heapify(heap)
    gone = [False] * graph.size
    order = []
    while heap:
        count, tie, node = heapq.heappop(heap)
        if gone[node]:
            continue
        if -count != left[node]:  # it has lost a neighbour since it was put here
            heapq.heappush(heap, (-left[node], tie, node))
            continue
        gone[node] = True
        order.append(node)
        for other in graph.near[node]:
            left[other] -= 1
    return order


def by_paths(graph, rng):
    """The node that the most shortest paths run through, from a list drawn up before the attack."""
    ties = rng.permutation(graph.size)
    return [int(n) for n in np.lexsort((ties, -np.round(betweenness(graph), 6)))]


PLANS = {"chance": by_chance, "most links": by_links, "most links left": by_links_left, "most paths": by_paths}


def largest_piece(graph, order):
    """
    The share of all nodes in the largest piece after 0, 1, 2 ... nodes of `order` are gone.

    Taking nodes out and searching the network again each time would be slow. Putting them back in the opposite order is
    quick, because two pieces that touch can only join (Newman and Ziff's method). The answer is the same, read backwards.
    """
    parent = [-1] * graph.size  # a root holds minus the size of its piece
    present = [False] * graph.size
    largest = 0
    sizes = [0]
    near = graph.near
    for node in reversed(order):
        present[node] = True
        root = node
        for other in near[node]:
            if not present[other]:
                continue
            while parent[other] >= 0:
                if parent[parent[other]] >= 0:
                    parent[other] = parent[parent[other]]  # shortens the way for next time
                other = parent[other]
            if other != root:
                if parent[other] < parent[root]:
                    other, root = root, other
                parent[root] += parent[other]
                parent[other] = root
        largest = max(largest, -parent[root])
        sizes.append(largest)
    return np.array(sizes[::-1]) / graph.size


def robustness(curve):
    """
    One number for a whole curve: the average size of the largest piece while every node is taken out in turn. It is
    near 0 for a star that loses its centre, and 0.5 at the very best.
    """
    return float(curve[1:].mean())


def breaking_point(curve, piece=0.05):
    """The share of nodes that have to go before the largest piece holds fewer than 5% of them."""
    return float(np.argmax(curve < piece)) / (len(curve) - 1)


def expected_breaking_point(graph):
    """
    What theory says for failures by chance in a large network (Cohen and others, 2000). It depends only on how uneven
    the numbers of links are: hubs push it towards 1.
    """
    k = graph.degrees
    if k.sum() == 0:
        return 0.0
    kappa = (k**2).mean() / k.mean()
    return max(0.0, 1 - 1 / (kappa - 1)) if kappa > 1 else 0.0


def average_curve(graphs, plan, rng, runs=1):
    """Averages over several networks of one size, and over several attacks on each when they are left to chance."""
    return np.mean([largest_piece(g, PLANS[plan](g, rng)) for g in graphs for _ in range(runs if plan == "chance" else 1)], axis=0)


def harden(graph, rng, tries=3000):
    """
    Swaps the ends of two links whenever that makes the network harder to break by going for the hubs. Every node keeps
    the number of links that it has, so nobody needs another port (Schneider and others, 2011).
    """
    links = list(graph.links)
    taken = set(links)

    def score(candidate):
        return robustness(largest_piece(candidate, by_links_left(candidate, np.random.default_rng(0))))

    best = score(graph)
    for _ in range(tries):
        i, j = (int(x) for x in rng.integers(len(links), size=2))
        (a, b), (c, d) = links[i], links[j]
        if rng.random() < 0.5:
            c, d = d, c
        first, second = (min(a, d), max(a, d)), (min(c, b), max(c, b))
        if len({a, b, c, d}) < 4 or first in taken or second in taken:
            continue
        changed = rebuilt(graph, [*(link for n, link in enumerate(links) if n not in (i, j)), first, second])
        better = score(changed)
        if better > best:
            taken -= {links[i], links[j]}
            taken |= {first, second}
            links[i], links[j] = first, second
            best = better
    return rebuilt(graph, links)


def rebuilt(graph, links):
    return type(graph)(graph.size, links, graph.names)
