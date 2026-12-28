"""Learn an aesthetic from "which fits better?" answers.

The model is a Bayesian Bradley-Terry model on photo features. Every photo has
a hidden score, weights @ features, and

    P(you pick A over B) = sigmoid(score of A - score of B)

The weights start from a prior that trusts the vibe you gave (references and
description) and nothing else. Your answers then move them. We find the most
likely weights with Newton's method and approximate the uncertainty around
them with a normal distribution (the Laplace approximation).
"""
import json
import sqlite3
from dataclasses import dataclass

import numpy as np

from .style import STYLE, fit_to_vibe, read_description

IMAGE_PARTS = 20       # principal components kept from the image model
TEST_EVERY = 5         # one question in five is kept for testing
ENOUGH_TO_TUNE = 15    # answers needed before the prior widths are tuned


@dataclass
class Library:
    ids: np.ndarray       # photo ids
    style: np.ndarray     # one row of style numbers per photo
    image: np.ndarray     # principal components of the embeddings

    def index(self) -> dict[int, int]:
        return {int(photo): i for i, photo in enumerate(self.ids)}


def load_library(con: sqlite3.Connection) -> Library:
    """The clean set. Photos not measured yet are left out."""
    rows = con.execute(f"""
        SELECT p.id, {", ".join(STYLE)}, e.vector
        FROM clean_photos p
        JOIN features f ON f.photo_id = p.id
        JOIN style s ON s.photo_id = p.id
        LEFT JOIN embeddings e ON e.photo_id = p.id
        ORDER BY p.id""").fetchall()
    ids = np.array([r["id"] for r in rows], dtype=np.int64)
    style = np.array([[r[name] for name in STYLE] for r in rows], dtype=float).reshape(-1, len(STYLE))
    image = np.zeros((len(rows), 0))
    if len(rows) > 2 and all(r["vector"] for r in rows):
        vectors = np.array([np.frombuffer(r["vector"], dtype=np.float32) for r in rows], dtype=float)
        image = principal_components(vectors, IMAGE_PARTS)
    return Library(ids, style, image)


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


def fit(x: np.ndarray, prior_mean: np.ndarray, prior_var: np.ndarray) -> Posterior:
    """x holds one row per answer: features of the winner minus the loser."""
    w, precision = prior_mean.copy(), 1 / prior_var

    def loss(w):
        return np.logaddexp(0, -x @ w).sum() + 0.5 * (precision * (w - prior_mean) ** 2).sum()

    for _ in range(50):
        p = _sigmoid(x @ w)
        gradient = -x.T @ (1 - p) + precision * (w - prior_mean)
        hessian = (x.T * (p * (1 - p))) @ x + np.diag(precision)
        step, size = np.linalg.solve(hessian, gradient), 1.0
        while loss(w - size * step) > loss(w) and size > 1e-6:
            size /= 2
        w = w - size * step
        if np.abs(size * step).max() < 1e-8:
            break
    p = _sigmoid(x @ w)
    hessian = (x.T * (p * (1 - p))) @ x + np.diag(precision)
    evidence = -loss(w) - 0.5 * np.linalg.slogdet(hessian)[1] - 0.5 * np.log(prior_var).sum()
    return Posterior(w, np.linalg.inv(hessian), float(evidence))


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
        # Column 0 is the match to the vibe, then style, then image model.
        self.features = np.column_stack([vibe, (library.style - centre) / spread, library.image])

        where = library.index()
        answers = con.execute("SELECT * FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL",
                              (aesthetic_id,)).fetchall()
        self.answered = len(answers)
        usable = [a for a in answers if a["winner"] and a["photo_a"] in where and a["photo_b"] in where]
        def differences(rows):
            won = [where[r["winner"]] for r in rows]
            lost = [where[r["photo_a"] + r["photo_b"] - r["winner"]] for r in rows]
            return self.features[won] - self.features[lost]
        self.train = differences([a for a in usable if not a["is_test"]])
        self.test = differences([a for a in usable if a["is_test"]])
        self.posterior = self._learn()

    def _learn(self) -> Posterior:
        columns = self.features.shape[1]
        mean = np.zeros(columns)
        mean[0] = 1.0 if self.has_vibe else 0.0
        groups = np.array([0] + [1] * len(STYLE) + [2] * self.library.image.shape[1])

        def attempt(style_sd, image_sd):
            sd = np.array([0.5, style_sd, image_sd])[groups]
            return fit(self.train, mean, sd ** 2)

        if len(self.train) < ENOUGH_TO_TUNE:
            return attempt(0.3, 0.3)
        # Let the answers say how much to trust each group (empirical Bayes).
        return max((attempt(a, b) for a in (0.05, 0.2, 0.5, 1.2) for b in (0.05, 0.2, 0.5, 1.2)),
                   key=lambda p: p.log_evidence)

    def scores(self) -> np.ndarray:
        return self.features @ self.posterior.mean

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
        return [{"id": int(self.library.ids[i]), "low": int(low[i]), "high": int(high[i])}
                for i in np.argsort(-self.scores(), kind="stable")]

    def report(self) -> dict:
        """How often each method picks the same photo as you on test questions."""
        n = len(self.test)
        right = int((self.test @ self.posterior.mean > 0).sum())
        low, high = wilson_interval(right, n)
        return {"questions": n, "right": right, "low": low, "high": high,
                "vibe_only_right": int((self.test[:, 0] > 0).sum()) if self.has_vibe else None}

    def next_pair(self, asked: set[frozenset], is_test: bool, rng) -> tuple[int, int] | None:
        """Random for a test; otherwise the pair whose answer teaches the most."""
        n = len(self.library.ids)
        if n < 2:
            return None
        # With few photos, consider every pair. Otherwise a random 2,000.
        a, b = np.triu_indices(n, 1) if n <= 60 else rng.integers(0, n, (2, 2000))
        new = [i for i in range(len(a)) if a[i] != b[i]
               and frozenset((int(self.library.ids[a[i]]), int(self.library.ids[b[i]]))) not in asked]
        if not new:
            return None
        a, b = a[new], b[new]
        if is_test:
            best = rng.integers(len(a))
        else:
            gap = self.features[a] - self.features[b]
            p = _sigmoid(gap @ self.posterior.mean)
            doubt = np.einsum("ij,jk,ik->i", gap, self.posterior.cov, gap)
            best = np.argmax(p * (1 - p) * doubt)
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
