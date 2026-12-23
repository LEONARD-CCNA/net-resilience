"""A network of numbered nodes, and three ways to grow one."""

import csv
from collections import deque

import numpy as np


class Graph:
    """Links go both ways. A node has no link to itself, and two nodes have one link at most."""

    def __init__(self, size, links, names=None):
        self.size = size
        self.links = sorted({(min(a, b), max(a, b)) for a, b in links if a != b})
        self.names = list(names) if names is not None else [str(i) for i in range(size)]
        self.near = [[] for _ in range(size)]
        for a, b in self.links:
            self.near[a].append(b)
            self.near[b].append(a)

    @property
    def degrees(self):
        return np.array([len(n) for n in self.near], dtype=int)

    def distances(self, start):
        """How many links away each node is, or -1 where there is no way."""
        away = [-1] * self.size
        away[start] = 0
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for other in self.near[node]:
                if away[other] < 0:
                    away[other] = away[node] + 1
                    queue.append(other)
        return away


def random_graph(size, links, rng):
    """Erdős and Rényi: every possible link is as likely as any other."""
    if links > size * (size - 1) // 2:
        raise ValueError(f"{size} nodes can't have {links} links")
    chosen = set()
    while len(chosen) < links:
        a, b = (int(x) for x in rng.integers(size, size=2))
        if a != b:
            chosen.add((min(a, b), max(a, b)))
    return Graph(size, chosen)


def scale_free_graph(size, each, rng):
    """
    Barabási and Albert: nodes arrive one at a time, and link to `each` others. A node with twice as many links is
    twice as likely to be picked, so the early ones grow into hubs.
    """
    if not 1 <= each < size:
        raise ValueError("a new node needs at least 1 link, and fewer than there are nodes")
    links = [(a, b) for a in range(each + 1) for b in range(a)]  # a small start where everyone is linked
    ends = [end for link in links for end in link]  # every node is in here once for each link it has
    for node in range(each + 1, size):
        picked = set()
        while len(picked) < each:
            picked.add(ends[rng.integers(len(ends))])
        for other in sorted(picked):
            links.append((node, other))
            ends += [node, other]
    return Graph(size, links)


def small_world_graph(size, each, shuffled, rng):
    """
    Watts and Strogatz: nodes in a ring, linked to their nearest neighbours, `each` on either side. Then a share
    `shuffled` of the links is moved to end somewhere at random. A few are enough to make the whole ring close.
    """
    if not 1 <= each < size / 2:
        raise ValueError("each node needs between 1 and half as many neighbours as there are nodes")
    links = {(min(a, b), max(a, b)) for a in range(size) for step in range(1, each + 1) for b in [(a + step) % size]}
    for link in sorted(links):
        if rng.random() < shuffled:
            start = link[int(rng.integers(2))]
            end = int(rng.integers(size))
            new = min(start, end), max(start, end)
            if start != end and new not in links:
                links.remove(link)
                links.add(new)
    return Graph(size, links)


def read_graph(path):
    """Reads a CSV file with a header and one link on each row. Only the first two columns count."""
    numbers = {}
    links = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        next(rows, None)
        for row in rows:
            if not any(cell.strip() for cell in row):
                continue
            if len(row) < 2 or not row[0].strip() or not row[1].strip():
                raise ValueError(f"{path}, line {rows.line_num}: a link needs two names")
            links.append(tuple(numbers.setdefault(cell.strip(), len(numbers)) for cell in row[:2]))
    if not links:
        raise ValueError(f"{path} has no links in it")
    return Graph(len(numbers), links, numbers)


def write_graph(path, graph):
    with open(path, "w", encoding="utf-8", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["from", "to"])
        out.writerows((graph.names[a], graph.names[b]) for a, b in graph.links)
