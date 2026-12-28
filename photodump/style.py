"""Describe how a photo looks (not what is in it), and read a vibe from
reference images or from a written description."""
import re

import numpy as np
from PIL import Image

# Each is a plain number, stored as a column in the database.
STYLE = ("brightness", "contrast", "saturation", "warmth", "vividness", "dark", "light", "clutter")


def measure_style(im: Image.Image) -> dict[str, float]:
    im = im.convert("RGB")
    im.thumbnail((384, 384))
    rgb = np.asarray(im, dtype=np.float32) / 255
    grey = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]  # much faster than max(axis=2)
    high, low = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    chroma = high - low
    return {
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "saturation": float((chroma / np.maximum(high, 1e-6)).mean()),
        "warmth": float((rgb[..., 0] - rgb[..., 2]).mean()),
        "vividness": float(np.quantile(chroma[::2, ::2], 0.9)),  # the most colorful part of the photo
        "dark": float((grey < 0.2).mean()),
        "light": float((grey > 0.75).mean()),
        "clutter": clutter(grey),
    }


def clutter(grey: np.ndarray, blocks: int = 16) -> float:
    """Share of the photo that has detail in it. Plain walls and sky score 0."""
    down, across = np.gradient(grey)
    edges = np.sqrt(down * down + across * across)
    rows, columns = (np.linspace(0, n, blocks + 1).astype(int) for n in edges.shape)
    sums = np.add.reduceat(np.add.reduceat(edges, rows[:-1], axis=0), columns[:-1], axis=1)
    return float((sums / np.outer(np.diff(rows), np.diff(columns)) > 0.02).mean())


# --- Screenshots of a photo grid ------------------------------------------

def split_grid(im: Image.Image) -> list[Image.Image]:
    """Cut a screenshot of a photo grid into its photos.

    Looks for thin straight lines of one color (white or black) that cut the
    picture into equal columns. Anything else is returned whole.
    """
    if "A" in im.getbands():
        im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im.convert("RGBA"))
    im = im.convert("RGB")
    grey = np.asarray(im.convert("L"), dtype=np.int16)
    best = []
    for picture in (grey, 255 - grey):  # white gaps, then black gaps
        solid = picture >= 235
        cells = _cells(solid | _thin_lines(picture), solid | _thin_lines(picture.T).T)
        if len(cells) > len(best):
            best = cells
    return [im.crop(box) for box in best] if len(best) >= 2 else [im]


def _thin_lines(picture: np.ndarray, reach: int = 4) -> np.ndarray:
    """Pixels brighter than what lies just above and below them. Resizing a
    screenshot greys out its thin white lines, but they still stand out."""
    if len(picture) <= 2 * reach:
        return np.zeros(picture.shape, dtype=bool)
    padded = np.pad(picture, ((reach, reach), (0, 0)), mode="edge")
    around = np.maximum(padded[:-2 * reach], padded[2 * reach:])
    return picture - around > 20


def _cells(row_gap: np.ndarray, column_gap: np.ndarray) -> list[tuple[int, int, int, int]]:
    height, width = row_gap.shape
    found = []
    for top, bottom in _runs(row_gap.mean(axis=1) < 0.9):
        if bottom - top < width * 0.08:
            continue  # a sliver of a row, or a line of text
        columns = _runs(column_gap[top:bottom].mean(axis=0) < 0.9)
        columns = [(a, b) for a, b in columns if b - a >= width * 0.08]
        widths = [b - a for a, b in columns]
        # A real grid row has equal columns that fill the width.
        if len(columns) >= 2 and max(widths) <= min(widths) * 1.06 and sum(widths) > width * 0.85:
            found += [(a, top, b, bottom) for a, b in columns]
    if not found:
        return []
    tallest = max(b[3] - b[1] for b in found)
    return [b for b in found if b[3] - b[1] >= tallest * 0.5]  # drop rows cut in half


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start and end of each stretch of True."""
    steps = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(steps[::2].tolist(), steps[1::2].tolist()))


# --- Written descriptions --------------------------------------------------

# What each word says about the look: +1 is more than usual, -1 is less.
WORDS = {
    "warm golden brown browns cozy cosy cream beige tan amber sunset sepia earthy": {"warmth": 1},
    "cool cold blue icy": {"warmth": -1},
    "muted neutral neutrals faded desaturated subdued": {"saturation": -1, "vividness": -1},
    "grey gray greys grays monochrome black-and-white": {"saturation": -1, "vividness": -1},
    "colorful colourful vibrant vivid saturated bold neon": {"saturation": 1, "vividness": 1},
    "dark moody night late-night dim deep black shadowy low-light": {"brightness": -1, "dark": 1},
    "bright airy sunny white": {"brightness": 1, "light": 1},
    "contrast contrasty dramatic punchy": {"contrast": 1},
    "soft dreamy gentle hazy flat": {"contrast": -1},
    "clean minimal minimalist simple uncluttered plain tidy empty quiet": {"clutter": -1},
    "busy chaotic cluttered messy detailed maximalist": {"clutter": 1},
}
MEANING = {word: effect for words, effect in WORDS.items() for word in words.split()}
PHRASES = {"black and white": "black-and-white", "low light": "low-light", "late night": "late-night",
           "low key": "low-light", "empty space": "empty", "negative space": "empty"}
NEGATIONS = {"no", "not", "nothing", "without", "never", "avoid", "isn't", "don't"}


def read_description(text: str) -> tuple[dict[str, float], list[str]]:
    """Return a direction for each style number, and the words that were understood.

    "Nothing bright or saturated" counts as the opposite of bright and
    saturated, up to the next comma or full stop.
    """
    text = text.lower().replace("\u2019", "'")
    for phrase, word in PHRASES.items():
        text = text.replace(phrase, word)
    direction, understood = dict.fromkeys(STYLE, 0.0), []
    for clause in re.split(r"[.,;:!?\n]|\bbut\b", text):
        sign = 1
        for word in re.findall(r"[a-z][a-z'-]*", clause):
            if word in NEGATIONS:
                sign = -1
            elif word in MEANING:
                for name, effect in MEANING[word].items():
                    direction[name] += sign * effect
                understood.append(word if sign > 0 else f"not {word}")
    # Repeating an idea makes it a bit stronger, not many times stronger.
    return {k: float(np.tanh(v)) for k, v in direction.items()}, understood


# --- How well photos fit ---------------------------------------------------

def fit_to_vibe(photos: np.ndarray, references: np.ndarray, direction: dict[str, float]) -> np.ndarray:
    """Score each photo (row) against the vibe. Higher fits better; 0 is average."""
    spread = photos.std(axis=0) + 1e-6
    score = np.zeros(len(photos))
    if len(references):
        # Qualities the references agree on count most; ones that vary count less.
        tolerance = np.sqrt(references.var(axis=0) + (0.5 * spread) ** 2)
        score -= _standard((((photos - references.mean(axis=0)) / tolerance) ** 2).mean(axis=1) ** 0.5)
    wanted = np.array([direction.get(name, 0.0) for name in STYLE])
    if wanted.any():
        score += _standard((photos - photos.mean(axis=0)) / spread @ wanted)
    return _standard(score)


def _standard(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-9) if x.std() > 1e-9 else np.zeros(len(x))
