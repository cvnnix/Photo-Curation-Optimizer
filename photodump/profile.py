"""Plan several posts at once, so that they also look good as a profile.

1. Covers. The first slides are chosen as a set of their own, with the same
   integer program as a single post: the best photos, from different kinds.
2. Filling. A second integer program shares out the other photos. x[i, p] is 1
   if photo i goes into post p, u[g, t, p] is 1 if post p holds at least t
   photos of kind g, and s[t, p] is 1 if post p has at least t slides:

       maximize    sum of (chance of fit[i] + MOOD * closeness[i, cover p]) * x[i, p]
                   - sum of REPEAT * (t - 1) * u[g, t, p]
                   + sum of (FILL - EVEN * t) * s[t, p]
       subject to  each photo in at most one post
                   sum of x[i, p] over kind g <= sum over t of u[g, t, p]
                   sum of x[i, p] over all i = sum over t of s[t, p]
                   at most PER_MOMENT photos per post from the same ten minutes

   Closeness compares light and color, so each post keeps the mood of its cover.
   EVEN makes posts equally long when there are too few photos to fill them.
   Choosing covers first keeps this fast: otherwise the posts are
   interchangeable, and the solver would search the same plan in every order.
3. Order. Slides are put in order as in a single post. Covers are placed on the
   three-column grid so that neighbors, across and down, show different things
   without jarring jumps in color. This step is a search from many random
   starts, so it is very good but not proven best.
"""
import sqlite3
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .post import (CANDIDATES, FILL, PER_MOMENT, REPEAT, SAME, SECONDS, arrange, choose, kinds,
                   moments, similarity, step_cost)
from .taste import Taste

MOOD = 0.3
EVEN = 2.0
COLUMNS = 3


@dataclass
class Draft:
    """One post. Before planning, it holds only what must stay in it."""
    photos: list[int] = field(default_factory=list)  # photo ids
    cover: int | None = None
    finished: bool = False                           # leave it exactly as it is
    id: int | None = None                            # for the caller's use


def lookalikes(taste: Taste, photos) -> set[int]:
    """These photos and every near-identical one."""
    where = taste.library.index()
    rows = [where[p] for p in photos if p in where]
    same = (similarity(taste)[rows] > SAME).any(axis=0)
    return set(photos) | {int(p) for p in taste.library.ids[same]}


def plan(con: sqlite3.Connection, taste: Taste, drafts: list[Draft], slides: int, unavailable: set[int],
         fill: bool = False, below: list[int] = ()) -> tuple[list[Draft], bool]:
    """Complete the drafts and return them in grid order, and whether the
    choice of photos is proven best. `below` are the covers of posts that
    already follow in the grid. Drafts that no photo is left for are dropped."""
    ids, where = taste.library.ids, taste.library.index()
    fit, scores, alike = taste.chance_of_fit(), taste.scores(), similarity(taste)
    style = taste.features[:, 1:9]
    held = [where[p] for d in drafts for p in d.photos if p in where]

    allowed = np.array([int(p) not in unavailable for p in ids], dtype=bool)
    if taste.knows_cutoff and not fill:
        allowed &= scores > taste.posterior.mean[-1]
    allowed[held] = False
    pool, most = [], slides * len(drafts) + CANDIDATES
    for i in np.argsort(-scores, kind="stable"):  # best first, without near-identical photos
        if len(pool) < most and allowed[i] and not (alike[i, held + pool] > SAME).any():
            pool.append(int(i))

    covers = [where[d.cover] for d in drafts if d.cover in where]
    proven = True
    if len(covers) < len(drafts) and pool:
        options = np.array(covers + pool)
        chosen, proven = choose(fit[options], alike[np.ix_(options, options)], moments(con, ids[options]),
                                len(drafts), len(covers))
        new = sorted((int(i) for i in options[chosen] if i not in covers), key=lambda i: -scores[i])
        for draft in (d for d in drafts if d.cover not in where):
            if new:
                draft.cover = int(ids[new[0]])
                draft.photos.append(draft.cover)
                pool.remove(new.pop(0))
    for d in drafts:  # no new cover left: open with the best photo it already has
        if d.cover not in where and d.photos:
            d.cover = max(d.photos, key=lambda p: scores[where[p]] if p in where else -np.inf)
    drafts = [d for d in drafts if d.photos]

    open_ = [d for d in drafts if not d.finished]
    if pool and open_:
        fixed = [[where[p] for p in d.photos] for d in open_]
        everyone = np.array([i for f in fixed for i in f] + pool)
        at = {int(i): n for n, i in enumerate(everyone)}
        lead = [where[d.cover] for d in open_]
        distance = ((style[pool][:, None] - style[lead][None]) ** 2).sum(axis=2)
        worth = fit[pool][:, None] + MOOD * np.exp(-distance / (2 * style.shape[1]))
        posts, sure = share_out(worth, [[at[i] for i in f] for f in fixed],
                                kinds(alike[np.ix_(everyone, everyone)]), moments(con, ids[everyone]), slides)
        proven &= sure
        for draft, extra in zip(open_, posts):
            draft.photos += [int(ids[pool[i]]) for i in extra]
    for d in open_:
        rows = [where[p] for p in d.photos]
        order = arrange(scores[rows], alike[np.ix_(rows, rows)], style[rows], d.photos.index(d.cover))
        d.photos = [d.photos[i] for i in order]

    grid = [where[d.cover] for d in drafts if d.cover in where] + [where[p] for p in below if p in where]
    if len(grid) == len(drafts) + len(below):
        order = arrange_grid(step_cost(alike[np.ix_(grid, grid)], style[grid]), len(drafts))
        drafts = [drafts[i] for i in order]
    return drafts, proven


def share_out(worth: np.ndarray, fixed: list[list[int]], alike_groups: list[list[int]],
              same_moment: list[list[int]], slides: int) -> tuple[list[list[int]], bool]:
    """Solve the filling program. `worth` has a row per free photo and a column
    per post. In the groups, photos are numbered with all fixed ones first."""
    n, posts = worth.shape
    before = sum(len(f) for f in fixed)
    value, rows, cols, values, low, high = worth.ravel().tolist(), [], [], [], [], []

    def limit(least, most, terms):
        for column, amount in terms:
            rows.append(len(high))
            cols.append(column)
            values.append(amount)
        low.append(least)
        high.append(most)

    for i in range(n):
        limit(-np.inf, 1, [(i * posts + p, 1) for p in range(posts)])
    for p, already in enumerate(fixed):
        x = lambda group: [((i - before) * posts + p, 1) for i in group if i >= before]
        for group in alike_groups:
            have, free = len(set(group) & set(already)), x(group)
            steps = range(len(value), len(value) + min(len(free), slides))
            value += [-REPEAT * (have + t) for t in range(len(steps))]
            limit(-np.inf, 0, free + [(u, -1) for u in steps])
        for group in same_moment:
            have, free = len(set(group) & set(already)), x(group)
            if have + len(free) > PER_MOMENT:
                limit(-np.inf, max(0, PER_MOMENT - have), free)
        places = range(len(value), len(value) + max(0, slides - len(already)))
        value += [FILL - EVEN * (len(already) + t) for t in range(len(places))]
        limit(0, 0, x(range(before, before + n)) + [(s, -1) for s in places])

    matrix = coo_matrix((values, (rows, cols)), shape=(len(high), len(value))).tocsr()
    result = milp(-np.array(value), integrality=np.ones(len(value)), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(matrix, low, high),
                  options={"time_limit": SECONDS, "mip_rel_gap": 1e-6})
    if result.x is None:  # out of time before finding anything: deal out the best photos
        order, room = np.argsort(-worth.max(axis=1)), [max(0, slides - len(f)) for f in fixed]
        seats = [p for t in range(max(room)) for p in range(posts) if t < room[p]]
        return [[int(i) for i, q in zip(order, seats) if q == p] for p in range(posts)], False
    x = result.x[:n * posts].reshape(n, posts) > 0.5
    return [np.flatnonzero(x[:, p]).tolist() for p in range(posts)], result.status == 0


def grid_cost(step: np.ndarray, order) -> float:
    order = np.asarray(order)
    across = np.arange(len(order) - 1)
    across = across[across % COLUMNS != COLUMNS - 1]
    return float(step[order[across], order[across + 1]].sum() + step[order[:-COLUMNS], order[COLUMNS:]].sum())


def arrange_grid(step: np.ndarray, movable: int, starts: int = 20) -> list[int]:
    """Order the first `movable` covers. The others stay below them, as given."""
    rng, rest = np.random.default_rng(0), list(range(movable, len(step)))
    best, lowest = list(range(movable)), np.inf
    for _ in range(starts if movable > 1 else 0):
        order = rng.permutation(movable).tolist()
        cost, better = grid_cost(step, order + rest), True
        while better:  # swap two covers for as long as that helps
            better = False
            for i in range(movable):
                for j in range(i + 1, movable):
                    order[i], order[j] = order[j], order[i]
                    new = grid_cost(step, order + rest)
                    if new < cost - 1e-9:
                        cost, better = new, True
                    else:
                        order[i], order[j] = order[j], order[i]
        if cost < lowest:
            best, lowest = order, cost
    return best
