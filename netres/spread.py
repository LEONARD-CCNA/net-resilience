"""Something that passes from neighbour to neighbour: news, or a fault that brings the next machine down."""

import numpy as np


def reach(graph, starts, chance, rng):
    """
    How many nodes hear it. Each one that hears it tells each neighbour once, and the neighbour takes it up with this
    chance.
    """
    heard = set(starts)
    fresh = list(heard)
    while fresh:
        told = [other for node in fresh for other in graph.near[node]]
        lucky = rng.random(len(told)) < chance
        fresh = [n for n in dict.fromkeys(other for other, yes in zip(told, lucky, strict=True) if yes) if n not in heard]
        heard.update(fresh)
    return len(heard)


def average_reach(graph, chance, rng, runs=200, hub=False):
    """The share of the network that hears it, starting from one node picked at random or from the best connected one."""
    best = int(np.argmax(graph.degrees))
    return float(np.mean([reach(graph, [best if hub else int(rng.integers(graph.size))], chance, rng) for _ in range(runs)])) / graph.size


def chance_to_catch_on(graph):
    """
    The chance per link above which something can spread through a large network instead of dying out. With hubs it can
    be very small.
    """
    k = graph.degrees
    spare = (k**2).mean() - k.mean()
    return float(k.mean() / spare) if spare > 0 else 1.0
