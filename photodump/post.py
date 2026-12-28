"""Build a post: choose the best set of photos, then put them in order.

Choosing is an integer program. Photos are first grouped into kinds that look
alike. x[i] is 1 if photo i is in the post, and u[g, t] is 1 if the post holds
at least t photos of kind g:

    maximize    sum of (FILL + chance of fit[i]) * x[i]
                - sum of REPEAT * (t - 1) * u[g, t]
    subject to  sum of x[i] <= slides asked for
                sum of x[i] over kind g <= sum over t of u[g, t]
                x[i] + x[j] <= 1          for each near-identical pair
                at most PER_MOMENT photos taken within the same ten minutes
                x[i] = 1                  for photos you locked

So the first photo of a kind is free, the second costs REPEAT, the third twice
that, and so on: another sunset gets in only if it fits much better than
something different. Photos that don't fit the aesthetic are left out before
solving, so the post comes back short instead of padded, unless you ask to fill
it with the closest ones. FILL makes a full post
worth more than any penalty. The solver is HiGHS, which proves the answer best.

(Penalizing each similar pair directly was tried first. It is a quadratic
problem, and the solver could not finish it in time with 60 photos.)
"""
import sqlite3
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial.distance import squareform

from .taste import Taste

FILL = 100.0
REPEAT = 0.12           # cost of a second photo of the same kind
SAME_KIND = 0.4         # photos at least this alike, on average, are one kind
SAME = 0.9              # photos this alike never appear together
PER_MOMENT = 2
MOMENT_SECONDS = 600
CANDIDATES = 120        # best-fitting photos given to the solver
SECONDS = 8


@dataclass
class Post:
    photos: list[int]     # photo ids in slide order
    proven_best: bool     # False if the solver ran out of time


def similarity(taste: Taste) -> np.ndarray:
    """How alike each two photos look, from -1 to 1 (0 is an average pair)."""
    x = taste.library.image
    if x.shape[1] == 0:
        x = taste.features[:, 1:-1]  # style numbers, if the image model is missing
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
    return x @ x.T


def kinds(alike: np.ndarray) -> list[list[int]]:
    """Group photos that look alike (average-linkage clustering)."""
    if len(alike) < 2:
        return [list(range(len(alike)))]
    distance = np.clip(1 - (alike + alike.T) / 2, 0, None)
    np.fill_diagonal(distance, 0)
    label = fcluster(linkage(squareform(distance, checks=False), "average"), 1 - SAME_KIND, "distance")
    return [np.flatnonzero(label == g).tolist() for g in np.unique(label)]


def moments(con: sqlite3.Connection, ids: np.ndarray) -> list[list[int]]:
    """Groups of photos taken close together, as positions in ids."""
    taken = dict(con.execute("SELECT id, taken_at FROM photos WHERE taken_at IS NOT NULL").fetchall())
    timed = sorted((datetime.fromisoformat(taken[i]), n) for n, i in enumerate(ids.tolist()) if i in taken)
    groups, start = [], None
    for when, n in timed:
        if start is None or (when - start).total_seconds() > MOMENT_SECONDS:
            groups.append([])
            start = when
        groups[-1].append(n)
    return groups


def build(con: sqlite3.Connection, taste: Taste, slides: int, locked: list[int], rejected: set[int],
          fill: bool = False) -> Post:
    """With fill, photos that don't quite fit may make up the numbers."""
    ids = taste.library.ids
    where = taste.library.index()
    fit, scores, alike = taste.chance_of_fit(), taste.scores(), similarity(taste)
    held = [where[p] for p in locked if p in where]
    allowed = np.array([int(p) not in rejected for p in ids], dtype=bool)
    if taste.knows_cutoff and not fill:
        allowed &= scores > taste.posterior.mean[-1]
    allowed[held] = False
    ranked = [int(i) for i in np.argsort(-scores, kind="stable") if allowed[i]]
    pool = np.array(held + ranked[:CANDIDATES], dtype=int)
    if len(pool) == 0:
        return Post([], True)
    chosen, proven = choose(fit[pool], alike[np.ix_(pool, pool)], moments(con, ids[pool]),
                            max(slides, len(held)), len(held))
    picked = pool[chosen]
    order = arrange(scores[picked], alike[np.ix_(picked, picked)], taste.features[picked, 1:9])
    return Post([int(ids[picked[i]]) for i in order], proven)


def choose(fit: np.ndarray, alike: np.ndarray, groups: list[list[int]], slides: int,
           locked: int = 0) -> tuple[np.ndarray, bool]:
    """Solve the integer program. The first `locked` photos must be included."""
    n = len(fit)
    value = (FILL + fit).tolist()
    rows, cols, values, limits = [], [], [], []

    def at_most(limit, terms):
        for column, amount in terms:
            rows.append(len(limits))
            cols.append(column)
            values.append(amount)
        limits.append(limit)

    at_most(slides, [(i, 1) for i in range(n)])
    for kind in kinds(alike):
        steps = range(len(value), len(value) + min(len(kind), slides))
        value += [-REPEAT * t for t in range(len(steps))]
        at_most(0, [(i, 1) for i in kind] + [(u, -1) for u in steps])
    # Rules never forbid a combination that you locked yourself.
    for i, j in zip(*np.triu_indices(n, 1)):
        if j >= locked and alike[i, j] > SAME:
            at_most(1, [(i, 1), (j, 1)])
    for group in groups:
        if len(group) > PER_MOMENT:
            at_most(max(PER_MOMENT, sum(i < locked for i in group)), [(i, 1) for i in group])

    lower = np.zeros(len(value))
    lower[:locked] = 1
    matrix = coo_matrix((values, (rows, cols)), shape=(len(limits), len(value))).tocsr()
    result = milp(-np.array(value), integrality=np.ones(len(value)), bounds=Bounds(lower, 1),
                  constraints=LinearConstraint(matrix, ub=limits),
                  options={"time_limit": SECONDS, "mip_rel_gap": 1e-6})
    if result.x is None:  # out of time before finding anything: keep the best fits
        return np.arange(min(slides, n)), False
    return np.flatnonzero(result.x[:n] > 0.5), result.status == 0


def step_cost(alike: np.ndarray, style: np.ndarray) -> np.ndarray:
    """How badly two photos go next to each other. Neighbors should show different
    things (low `alike`) without jarring jumps in color and light."""
    jump = np.linalg.norm(style[:, None] - style[None], axis=2)
    return alike + 0.5 * jump / (jump.mean() + 1e-9)


def arrange(scores: np.ndarray, alike: np.ndarray, style: np.ndarray, first: int | None = None) -> list[int]:
    """Order the slides, opening with `first` or else the best photo."""
    if first is None:
        first = int(np.argmax(scores))
    rest = np.array([i for i in range(len(scores)) if i != first], dtype=int)
    if len(rest) < 2:
        return [first, *rest.tolist()]
    step = step_cost(alike, style)
    return [first] + rest[shortest_path(step[first, rest], step[np.ix_(rest, rest)])].tolist()


def shortest_path(start: np.ndarray, step: np.ndarray) -> list[int]:
    """The cheapest way to visit every item once (the Held-Karp algorithm).

    cost[visited, i] is the cheapest path through the set `visited`, a bitmask,
    that ends at i. It is filled in by set size, so 20 slides take about a
    second instead of the 10^17 orders there are to try.
    """
    m = len(start)
    cost = np.full((1 << m, m), np.inf, dtype=np.float32)
    cost[1 << np.arange(m), np.arange(m)] = start
    masks = np.arange(1 << m)
    sizes = np.bitwise_count(masks)
    for size in range(2, m + 1):
        level = masks[sizes == size]
        for j in range(m):
            has_j = level[(level >> j) & 1 == 1]
            cost[has_j, j] = (cost[has_j ^ (1 << j)] + step[:, j].astype(np.float32)).min(axis=1)
    visited, path = (1 << m) - 1, []
    ending = cost[visited]
    while True:
        last = int(np.argmin(ending))
        path.append(last)
        visited ^= 1 << last
        if not visited:
            return path[::-1]
        ending = cost[visited] + step[:, last]
