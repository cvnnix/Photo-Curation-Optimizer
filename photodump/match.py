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

# How to describe a quality that is (too low, too high).
IS = {
    "brightness": ("darker", "brighter"),
    "contrast": ("flatter", "more contrasty"),
    "saturation": ("less colorful", "more colorful"),
    "warmth": ("cooler", "warmer"),
    "clutter": ("plainer", "busier"),
}
HAS = {
    "vividness": ("weaker color accents", "stronger color accents"),
    "dark": ("less deep shadow", "more deep shadow"),
    "light": ("less bright area", "more bright area"),
}
# Pairs that say nearly the same thing. Only the first one found is mentioned.
ALIKE = {"brightness": {"dark", "light"}, "dark": {"brightness"}, "light": {"brightness"},
         "saturation": {"vividness"}, "vividness": {"saturation"}}
OFF = 0.4               # a quality this far from the examples is worth mentioning
PLENTY = 0.7            # at least this close is always a match
USUAL = 0.6             # the lowest good match, until there are enough examples to tell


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


def lowest_good_match(references: np.ndarray) -> float:
    """Below this, a photo doesn't match: nine in ten examples match the others
    better. Examples that are all nearly the same don't raise it past PLENTY."""
    if len(references) < 5:
        return USUAL
    usual = np.quantile([match(references[i:i + 1], np.delete(references, i, axis=0))[0]
                              for i in range(len(references))], 0.1)
    return min(float(usual), PLENTY)


def differences(photo: np.ndarray, references: np.ndarray, at_least: int = 0) -> str:
    """What sets a photo apart, such as "is brighter and busier than your
    examples". Empty if nothing stands out, unless `at_least` asks for more."""
    close, low = closeness(photo[None], references)[0], photo < references.mean(axis=0)
    named = []
    for i in np.argsort(close):
        if len(named) < 3 and (close[i] < OFF or len(named) < at_least):
            if not ALIKE.get(STYLE[i], set()) & {name for name, _ in named}:
                named.append((STYLE[i], 0 if low[i] else 1))
    parts = [f"{verb} {' and '.join(words)}" for verb, table in (("is", IS), ("has", HAS))
             if (words := [table[name][side] for name, side in named if name in table])]
    if len(parts) == 2:
        return f"{parts[0]}, and {parts[1]}, than your examples"
    return f"{parts[0]} than your examples" if parts else ""


def why_no_match(photo: np.ndarray, references: np.ndarray) -> str:
    """What is wrong with a photo that doesn't match, or "" if it does."""
    if match(photo[None], references)[0] >= lowest_good_match(references):
        return ""
    return differences(photo, references, at_least=1)


def apply_edits(im: Image.Image, edits: dict[str, float]) -> Image.Image:
    """Approximate the phone's sliders. Each step is about a 10 to 20% change.

    The page repeats this in JavaScript for its live preview (`paint` in
    index.html), so change both together.
    """
    x = np.array(im.convert("RGB"))
    amount = {name: edits.get(name, 0) for name in EDITS}
    # Brightness and contrast change every channel the same way: use a table.
    table = (np.arange(256, dtype=np.float32) / 255) ** np.float32(1.18 ** -amount["Brightness"])
    table = 0.5 + (table - 0.5) * np.float32(1 + 0.12 * amount["Contrast"])
    color = np.float32(1 + 0.2 * amount["Saturation"])
    warmth = np.array([1 + 0.04 * amount["Warmth"], 1, 1 - 0.04 * amount["Warmth"]], dtype=np.float32)
    for top in range(0, len(x), 256):  # in strips, so a 48 MP photo doesn't fill the memory
        part = table[x[top:top + 256]]
        grey = (part @ np.array([0.299, 0.587, 0.114], dtype=np.float32))[..., None]
        part = (grey + (part - grey) * color) * warmth
        x[top:top + 256] = (part.clip(0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(x)


def suggest(im: Image.Image, references: np.ndarray, now: dict[str, float] = {}) -> dict:
    """The current match, the edits worth making, and the match after them.

    `im` is the original and `now` the edits it has already. Suggestions replace
    those, so they are only given if they do clearly better."""
    im = im.convert("RGB")
    im.thumbnail((384, 384))

    def measured(edits):
        style = measure_style(apply_edits(im, edits) if edits else im)
        return np.array([[style[name] for name in STYLE]])

    edits = {}
    best = float(match(measured({}), references)[0])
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

    before = float(match(measured(now), references)[0])
    ideal = {"steps": edits, "match": best}  # for the editor, also if you did as well yourself
    if now and best < before + WORTH_IT:
        edits, best = {}, before
    after = measured(edits or now)
    close = closeness(after, references)[0]
    clutter = STYLE.index("clutter")
    return {
        "match": before, "after": best, "ideal": ideal,
        "edits": [{"name": n, "steps": k, "text": f"{'Raise' if k > 0 else 'Lower'} {n} {STRENGTH[abs(k)]}"}
                  for n, k in edits.items()],
        "still_off": differences(after[0], references),
        "too_busy": bool(close[clutter] < OFF and after[0, clutter] > references[:, clutter].mean()),
    }
