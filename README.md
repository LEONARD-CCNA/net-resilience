# net-resilience

Takes networks apart, by accident and on purpose, to see what holds them together. It compares the three classic kinds of network, and it finds the weak points of your own. Python with NumPy and Matplotlib.

It grew out of three pieces of coursework at KCA University about random, scale-free and small-world networks. The question they kept coming back to was why the internet hardly notices when a random router fails, and what would happen if someone picked the routers with care.

![Three charts, one for each kind of network, of how much stays in the largest piece as nodes go. When nodes go by chance, all three shrink slowly. In the scale-free network, taking the best connected nodes first breaks it at about 17%](docs/attacks.png)

A scale-free network has a few hubs with very many links, as the web and air routes do. It takes failures better than the others: 79% of its nodes have to go by chance before it falls to pieces. Go for the hubs and 15% will do.

## Try it

You need Python 3.11 or later.

```bash
pip install .
netres test sample/fibre.csv
```

The sample is a made-up fibre network between 39 Kenyan towns. The towns are real and the links are not.

```text
39 nodes and 52 links.

If one goes, these cut others off:
  Nairobi   9 cut off
  Mombasa   3 cut off
  Isiolo    2 cut off
  ...

New links that would help most (nodes cut off, summed over every single failure: 21 now)
  Moyale - Lamu     8 left
  Namanga - Migori  4 left
  Mandera - Lodwar  2 left

Nodes that have to go before the largest piece holds fewer than half
  by chance           12 of 39
  by most links        2 of 39
```

For your own network, make a CSV file with a header and one link on each row.

| Command | What it does |
| --- | --- |
| `netres test FILE` | Weak points, links with no way round, the new links that would help most, and how it stands up to failures and attacks |
| `netres compare` | The table and the chart above, for networks grown at random. Takes about 20 seconds |
| `netres spread` | How far news, or a fault that jumps to the next machine, gets in each kind of network |
| `netres harden FILE OUT` | Swaps the ends of links until the network is harder to break, with the same number of links at every node |

`--chart picture.png` draws the first three.

## Four ways to lose nodes

- **By chance:** failures.
- **By most links:** the best connected first, from a list made before the attack.
- **By most links left:** the same, but looking again after every hit. This is usually the worst.
- **By most paths:** the nodes that the most shortest paths run through. A node with two links can matter most, if it is the only bridge.

One surprise in the chart is the small world, where the list made beforehand does more harm than looking again. Almost every node there has four links. Looking again always picks a node whose neighbours are all still up, so the hits are spread out, and it takes hits side by side to cut a ring.

## How it is quick

The plain way is to take a node out, search the whole network for its largest piece, and do it again. That is a search for every node. Newman and Ziff turned it round: start from nothing and put the nodes back in the opposite order. Two pieces that touch can only join, which a union-find structure tracks in almost no time. The sizes come out the same, read backwards, and a network of 1,000 nodes takes a few thousandths of a second.

## How it is checked

```bash
python -m unittest
```

- The quick way against the plain way, on 30 networks, for all four attacks and after every node.
- Paths and weak points against counting every path and taking every part out.
- Known theory: a random network with 3 links a node comes apart when two in three have failed, news catches on above a 25% chance when there are 4 links a node, and a scale-free network has 4 times as many nodes with 8 links as with 16.
- The finding this began with, from Albert, Jeong and Barabási in 2000: scale-free networks beat random ones at failures, and lose to them under attack.

## Not covered

- A link either works or doesn't. There is no capacity, so it can't show one failure overloading the next line and starting a cascade.
- The advice on new links knows nothing about distance or cost. Moyale to Lamu would be a long trench.
- Trying every new link is only done for networks of up to 120 nodes. `--add 0` skips it.
