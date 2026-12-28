"""Learn an aesthetic from "which fits better?" answers.

The model is a Bayesian choice model. Every photo has a hidden score, weights @
features, and "neither fits" is a third option with a score of its own, the
cutoff. The chance of each answer is

    P(pick A) = exp(score A) / (exp(score A) + exp(score B) + exp(cutoff))

This is the conditional logit with an outside option from economics. Leaving
out the third option gives the Bradley-Terry model, which is what answers from
before the "neither" button use. A photo fits if its score beats the cutoff.

The weights start from a prior that trusts the vibe you gave (references and
description) and nothing else. Your answers then move them. We find the most
likely weights with Newton's method and approximate the uncertainty around
them with a normal distribution (the Laplace approximation).
"""
import json
import sqlite3
import threading
from dataclasses import dataclass

import numpy as np

from .style import STYLE, fit_to_vibe, read_description

IMAGE_PARTS = 20       # principal components kept from the image model
TEST_EVERY = 5         # one question in five is kept for testing
ENOUGH_TO_TUNE = 15    # answers needed before the prior widths are tuned
ENOUGH_FOR_CUTOFF = 10 # answers with a "neither" option needed to trust the cutoff


@dataclass
class Library:
    ids: np.ndarray       # photo ids
    style: np.ndarray     # one row of style numbers per photo
    image: np.ndarray     # principal components of the embeddings

    def index(self) -> dict[int, int]:
        return {int(photo): i for i, photo in enumerate(self.ids)}


_parts: dict = {}  # the last principal components, which take most of the time
_parts_lock = threading.Lock()


def load_library(con: sqlite3.Connection) -> Library:
    """The clean set, as edited by you. Photos not measured yet are left out."""
    looks = ", ".join(f"COALESCE(json_extract(d.style, '$.{name}'), {name}) AS {name}" for name in STYLE)
    rows = con.execute(f"""
        SELECT p.id, p.mtime_ns, e.rowid IS NOT NULL AS embedded, {looks}
        FROM clean_photos p
        JOIN features f ON f.photo_id = p.id
        JOIN style s ON s.photo_id = p.id
        LEFT JOIN embeddings e ON e.photo_id = p.id
        LEFT JOIN edits d ON d.photo_id = p.id
        ORDER BY p.id""").fetchall()
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    style = np.array([[r[name] for name in STYLE] for r in rows], dtype=float).reshape(-1, len(STYLE))
    if len(rows) < 3 or not all(r["embedded"] for r in rows):
        return Library(ids, style, np.zeros((len(rows), 0)))
    # Embeddings only change when a file does, so the same photos give the same parts.
    file = con.execute("PRAGMA database_list").fetchone()["file"]
    key = (file, tuple((r["id"], r["mtime_ns"]) for r in rows))
    with _parts_lock:
        if key not in _parts:
            vectors = dict(con.execute("SELECT photo_id, vector FROM embeddings").fetchall())
            x = np.array([np.frombuffer(vectors[i], dtype=np.float32) for i in ids.tolist()], dtype=float)
            _parts.clear()
            _parts[key] = principal_components(x, IMAGE_PARTS)
        return Library(ids, style, _parts[key])


def principal_components(x: np.ndarray, keep: int) -> np.ndarray:
    x = x - x.mean(axis=0)
    if len(x) < x.shape[1]:   # the smaller of the two square matrices is quicker
        values, vectors = np.linalg.eigh(x @ x.T)
        parts = vectors * np.sqrt(np.maximum(values, 0))
    else:
        parts = x @ np.linalg.eigh(x.T @ x)[1]
    parts = parts[:, ::-1][:, :keep]
    # Scale so that all components together weigh as much as the style numbers.
    return parts * np.sqrt(len(STYLE) * len(x) / max((parts ** 2).sum(), 1e-12))


@dataclass
class Posterior:
    mean: np.ndarray
    cov: np.ndarray
    log_evidence: float


@dataclass
class Answers:
    """Up to three options per question: photo A, photo B and "neither"."""
    options: np.ndarray   # questions x 3 x features
    offered: np.ndarray   # questions x 3, False where "neither" was not offered
    chosen: np.ndarray    # 0, 1 or 2

    def __len__(self):
        return len(self.chosen)


def fit(answers: Answers, prior_mean: np.ndarray, prior_var: np.ndarray) -> Posterior:
    w, precision = prior_mean.copy(), 1 / prior_var
    x, each = answers.options, np.arange(len(answers))

    def loss(w):
        return (-np.log(choice_probabilities(x @ w, answers.offered)[each, answers.chosen] + 1e-300).sum()
                + 0.5 * (precision * (w - prior_mean) ** 2).sum())

    def slopes(w):
        p = choice_probabilities(x @ w, answers.offered)
        expected = np.einsum("qo,qof->qf", p, x)
        gradient = (expected - x[each, answers.chosen]).sum(axis=0) + precision * (w - prior_mean)
        hessian = np.einsum("qo,qof,qog->fg", p, x, x, optimize=True) - expected.T @ expected
        return gradient, hessian + np.diag(precision)

    for _ in range(50):
        gradient, hessian = slopes(w)
        step, size = np.linalg.solve(hessian, gradient), 1.0
        while loss(w - size * step) > loss(w) and size > 1e-6:
            size /= 2
        w = w - size * step
        if np.abs(size * step).max() < 1e-8:
            break
    hessian = slopes(w)[1]
    evidence = -loss(w) - 0.5 * np.linalg.slogdet(hessian)[1] - 0.5 * np.log(prior_var).sum()
    return Posterior(w, np.linalg.inv(hessian), float(evidence))


def choice_probabilities(scores: np.ndarray, offered) -> np.ndarray:
    scores = np.where(offered, scores, -np.inf)
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class Taste:
    """Everything known about one aesthetic, ready to score the library."""

    def __init__(self, con: sqlite3.Connection, aesthetic_id: int, library: Library):
        self.library = library
        row = con.execute("SELECT description FROM aesthetics WHERE id = ?", (aesthetic_id,)).fetchone()
        references = [json.loads(r["style"]) for r in con.execute(
            "SELECT style FROM reference_images WHERE aesthetic_id = ?", (aesthetic_id,))]
        direction, _ = read_description(row["description"])
        self.has_vibe = bool(references) or any(direction.values())
        n = len(library.ids)
        vibe = fit_to_vibe(library.style, np.array([[r[k] for k in STYLE] for r in references]),
                           direction) if n else np.zeros(0)
        spread = library.style.std(axis=0) + 1e-9 if n else 1
        centre = library.style.mean(axis=0) if n else 0
        # Column 0 is the match to the vibe, then style, then image model. The
        # last column is 0 for photos and 1 for "neither"; its weight is the cutoff.
        self.features = np.column_stack([vibe, (library.style - centre) / spread, library.image,
                                         np.zeros(n)])
        self.neither = np.zeros(self.features.shape[1])
        self.neither[-1] = 1

        where = library.index()
        rows = con.execute("SELECT * FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL",
                           (aesthetic_id,)).fetchall()
        self.answered = len(rows)
        usable = [r for r in rows if (r["winner"] or r["neither"])
                  and r["photo_a"] in where and r["photo_b"] in where]

        def collect(rows) -> Answers:
            options = np.array([[self.features[where[r["photo_a"]]], self.features[where[r["photo_b"]]],
                                 self.neither] for r in rows]).reshape(-1, 3, len(self.neither))
            offered = np.array([[True, True, bool(r["offered_neither"])] for r in rows], dtype=bool).reshape(-1, 3)
            chosen = [2 if r["neither"] else int(r["winner"] == r["photo_b"]) for r in rows]
            return Answers(options, offered, np.array(chosen, dtype=int))
        self.train = collect([r for r in usable if not r["is_test"]])
        self.test = collect([r for r in usable if r["is_test"]])
        self.knows_cutoff = int(self.train.offered[:, 2].sum()) >= ENOUGH_FOR_CUTOFF
        self.posterior = self._learn()

    def _learn(self) -> Posterior:
        mean = np.zeros(self.features.shape[1])
        if self.has_vibe:
            mean[0], mean[-1] = 1.0, 0.5  # to begin with, about a third of photos fit
        groups = np.array([0] + [1] * len(STYLE) + [2] * self.library.image.shape[1] + [3])

        def attempt(style_sd, image_sd):
            sd = np.array([0.5, style_sd, image_sd, 1.0])[groups]
            return fit(self.train, mean, sd ** 2)

        if len(self.train) < ENOUGH_TO_TUNE:
            return attempt(0.3, 0.3)
        # Let the answers say how much to trust each group (empirical Bayes).
        return max((attempt(a, b) for a in (0.05, 0.2, 0.5, 1.2) for b in (0.05, 0.2, 0.5, 1.2)),
                   key=lambda p: p.log_evidence)

    def scores(self) -> np.ndarray:
        return self.features @ self.posterior.mean

    def chance_of_fit(self) -> np.ndarray:
        """Chance that you would pick each photo over "neither", allowing for
        how unsure the model still is (MacKay's approximation)."""
        gap = self.features - self.neither
        doubt = np.einsum("ij,jk,ik->i", gap, self.posterior.cov, gap)
        return _sigmoid(gap @ self.posterior.mean / np.sqrt(1 + np.pi * doubt / 8))

    def ranking(self, draws: int = 200) -> list[dict]:
        """Photos best first, each with the range its rank probably lies in."""
        n = len(self.library.ids)
        if n == 0:
            return []
        rng = np.random.default_rng(0)
        root = np.linalg.cholesky(self.posterior.cov)
        weights = self.posterior.mean[:, None] + root @ rng.standard_normal((len(root), draws))
        order = np.argsort(-(self.features @ weights), axis=0)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(1, n + 1)[:, None], axis=0)
        low, high = np.quantile(ranks, [0.1, 0.9], axis=1, method="nearest")
        fits = self.scores() > self.posterior.mean[-1]
        return [{"id": int(self.library.ids[i]), "low": int(low[i]), "high": int(high[i]),
                 "fits": bool(fits[i]) if self.knows_cutoff else None}
                for i in np.argsort(-self.scores(), kind="stable")]

    def report(self) -> dict:
        """How often the model agrees with you on test questions."""
        t, w = self.test, self.posterior.mean
        picked = t.chosen < 2
        gap = (t.options[:, 0] - t.options[:, 1]) * np.where(t.chosen == 0, 1, -1)[:, None]
        gap = gap[picked]  # features of the photo you picked minus the other one
        n, right = len(gap), int((gap @ w > 0).sum())
        low, high = wilson_interval(right, n)
        # Separately: did it know whether either photo fits at all?
        asked = t.offered[:, 2]
        says_neither = (t.options @ w).argmax(axis=1) == 2
        return {"questions": n, "right": right, "low": low, "high": high,
                "vibe_only_right": int((gap[:, 0] > 0).sum()) if self.has_vibe else None,
                "fit_questions": int(asked.sum()),
                "fit_right": int((says_neither == (t.chosen == 2))[asked].sum())}

    def next_pair(self, asked: set[frozenset], is_test: bool, rng,
                  avoid: set[int] = frozenset()) -> tuple[int, int] | None:
        """Random for a test; otherwise the pair whose answer teaches the most."""
        n = len(self.library.ids)
        if n < 2:
            return None
        # With few photos, consider every pair. Otherwise a random 2,000.
        a, b = np.triu_indices(n, 1) if n <= 60 else rng.integers(0, n, (2, 2000))
        first, second = self.library.ids[a].tolist(), self.library.ids[b].tolist()
        new = [i for i, (x, y) in enumerate(zip(first, second))
               if x != y and x not in avoid and y not in avoid and frozenset((x, y)) not in asked]
        if not new:
            return None
        a, b = a[new], b[new]
        if is_test:
            best = rng.integers(len(a))
        else:
            options = np.stack([self.features[a], self.features[b],
                                np.broadcast_to(self.neither, self.features[a].shape)], axis=1)
            p = choice_probabilities(options @ self.posterior.mean, True)
            gap = options - np.einsum("qo,qof->qf", p, options)[:, None]
            doubt = np.einsum("qof,fg,qog->qo", gap, self.posterior.cov, gap, optimize=True)
            best = np.argmax((p * doubt).sum(axis=1))
        pair = [int(self.library.ids[a[best]]), int(self.library.ids[b[best]])]
        rng.shuffle(pair)
        return pair[0], pair[1]


def wilson_interval(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for a share, reliable for small samples."""
    if n == 0:
        return 0.0, 1.0
    share = right / n
    middle = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z / (1 + z * z / n) * np.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return float(max(0, middle - half)), float(min(1, middle + half))


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
