"""How closely a photo matches the example images, and edits that would help.

The match is an average of eight closeness scores, one per style number:

    closeness = exp(-z^2 / 2),   z = (photo - average example) / tolerance

The tolerance is how much the examples differ among themselves, with a minimum
so that very similar examples don't demand perfection. 100% means "right at the
center of your examples in every way". The examples themselves score below 100%
because they differ from each other, so their own average is shown for comparison.

Suggested edits come from trying them: the photo is adjusted in small steps, its
style is measured again, and an edit is kept only if it raises the match clearly.
"""
import numpy as np
from PIL import Image

from .style import STYLE, measure_style

# The smallest tolerance per style number, in the order of STYLE.
LEAST = np.array([0.08, 0.04, 0.10, 0.04, 0.08, 0.12, 0.08, 0.12])
WORTH_IT = 0.03         # an edit must raise the match by at least this much
STRENGTH = {1: "a little", 2: "a fair amount"}  # stronger edits start to look fake
EDITS = ("Brightness", "Contrast", "Saturation", "Warmth")  # sliders in iPhone Photos

# What to say about a quality that is still off, when it is (too low, too high).
SAY = {
    "brightness": ("is darker than your examples", "is brighter than your examples"),
    "contrast": ("is flatter than your examples", "is more contrasty than your examples"),
    "saturation": ("is less colorful than your examples", "is more colorful than your examples"),
    "warmth": ("is cooler than your examples", "is warmer than your examples"),
    "vividness": ("lacks the color accents your examples have", "has brighter color accents than your examples"),
    "dark": ("has less deep shadow than your examples", "has more deep shadow than your examples"),
    "light": ("has less bright area than your examples", "has more bright area than your examples"),
    "clutter": ("is plainer than your examples", "is busier than your examples"),
}


def closeness(photos: np.ndarray, references: np.ndarray) -> np.ndarray:
    """One row per photo, one column per style number, from 0 to 1."""
    tolerance = np.sqrt(references.var(axis=0) + LEAST ** 2)
    return np.exp(-0.5 * ((photos - references.mean(axis=0)) / tolerance) ** 2)


def match(photos: np.ndarray, references: np.ndarray) -> np.ndarray:
    return closeness(photos, references).mean(axis=1)


def examples_match(references: np.ndarray) -> float | None:
    """How well each example matches the others, on average."""
    if len(references) < 3:
        return None
    return float(np.mean([match(references[i:i + 1], np.delete(references, i, axis=0))[0]
                          for i in range(len(references))]))


def apply_edits(im: Image.Image, edits: dict[str, int]) -> Image.Image:
    """Approximate the phone's sliders. Each step is about a 10 to 20% change."""
    x = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    if k := edits.get("Brightness"):
        x = x ** (1.18 ** -k)
    if k := edits.get("Contrast"):
        x = 0.5 + (x - 0.5) * (1 + 0.12 * k)
    if k := edits.get("Saturation"):
        grey = (x @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
        x = grey + (x - grey) * (1 + 0.2 * k)
    if k := edits.get("Warmth"):
        x = x * np.array([1 + 0.04 * k, 1, 1 - 0.04 * k], dtype=np.float32)
    return Image.fromarray((x.clip(0, 1) * 255 + 0.5).astype(np.uint8))


def suggest(im: Image.Image, references: np.ndarray) -> dict:
    """The current match, the edits worth making, and the match after them."""
    im = im.convert("RGB")
    im.thumbnail((384, 384))

    def measured(edits):
        style = measure_style(apply_edits(im, edits) if edits else im)
        return np.array([[style[name] for name in STYLE]])

    edits = {}
    before = best = float(match(measured({}), references)[0])
    while True:  # add or change the single most useful edit until none is worth it
        options = [{**edits, name: k} for name in EDITS for k in (-2, -1, 1, 2)
                   if edits.get(name) != k]
        # A bigger change must earn its place, so weaker edits win ties.
        score = lambda e: float(match(measured(e), references)[0]) - 0.01 * sum(map(abs, e.values()))
        candidate = max(options, key=score)
        reached = float(match(measured(candidate), references)[0])
        if reached < best + WORTH_IT:
            break
        edits, best = candidate, reached

    after = measured(edits)
    close = closeness(after, references)[0]
    low = after[0] < references.mean(axis=0)
    still_off = [SAY[STYLE[i]][0 if low[i] else 1] for i in np.argsort(close) if close[i] < 0.4][:2]
    return {
        "match": before, "after": best,
        "edits": [{"name": n, "steps": k, "text": f"{'Raise' if k > 0 else 'Lower'} {n} {STRENGTH[abs(k)]}"}
                  for n, k in edits.items()],
        "still_off": still_off,
        "too_busy": bool(close[STYLE.index("clutter")] < 0.4 and not low[STYLE.index("clutter")]),
    }
