"""What a network looks like, and which of its parts it can't do without."""

import numpy as np


def clustering(graph):
    """The share of a node's neighbours who are linked to each other, averaged over the nodes."""
    near = [set(n) for n in graph.near]
    total = 0.0
    for neighbours in near:
        k = len(neighbours)
        if k > 1:
            total += sum(len(near[n] & neighbours) for n in neighbours) / (k * (k - 1))
    return total / graph.size


def path_length(graph, rng, samples=100):
    """The average number of steps between two nodes that can reach each other, measured from some of the nodes."""
    starts = range(graph.size) if graph.size <= samples else rng.choice(graph.size, samples, replace=False)
    steps = [d for start in starts for d in graph.distances(int(start)) if d > 0]
    return float(np.mean(steps)) if steps else 0.0


def betweenness(graph):
    """
    How many of the shortest paths between other nodes run through each one (Brandes' method). A node can have few links
    and still be the only bridge between two halves.
    """
    score = np.zeros(graph.size)
    for start in range(graph.size):
        order, before = [start], [[] for _ in range(graph.size)]
        paths = [0] * graph.size
        away = [-1] * graph.size
        paths[start], away[start] = 1, 0
        for node in order:  # grows while we walk along it
            for other in graph.near[node]:
                if away[other] < 0:
                    away[other] = away[node] + 1
                    order.append(other)
                if away[other] == away[node] + 1:
                    paths[other] += paths[node]
                    before[other].append(node)
        share = [0.0] * graph.size
        for node in reversed(order):
            for earlier in before[node]:
                share[earlier] += paths[earlier] / paths[node] * (1 + share[node])
            if node != start:
                score[node] += share[node]
    return score / 2  # each pair was counted from both ends


def weak_points(graph):
    """
    The nodes and links that split a part of the network off when they go (Tarjan's method, without recursion so that a
    long chain doesn't run out of stack).
    """
    found = [-1] * graph.size  # the order in which nodes were reached
    low = [0] * graph.size  # the earliest node that can be reached without going back the way we came
    nodes, links = set(), []
    clock = 0
    for root in range(graph.size):
        if found[root] >= 0:
            continue
        found[root] = low[root] = clock
        clock += 1
        branches = 0
        stack = [(root, -1, iter(graph.near[root]))]
        while stack:
            node, parent, rest = stack[-1]
            other = next(rest, None)
            if other is None:
                stack.pop()
                if parent >= 0:
                    low[parent] = min(low[parent], low[node])
                    if low[node] > found[parent]:
                        links.append((min(node, parent), max(node, parent)))
                    if parent == root:
                        branches += 1
                    elif low[node] >= found[parent]:
                        nodes.add(parent)
            elif found[other] < 0:
                found[other] = low[other] = clock
                clock += 1
                stack.append((other, node, iter(graph.near[other])))
            elif other != parent:
                low[node] = min(low[node], found[other])
        if branches > 1:
            nodes.add(root)
    return sorted(nodes), sorted(links)
