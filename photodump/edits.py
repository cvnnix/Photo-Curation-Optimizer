"""Your own edits to a photo. The original file is never changed.

An edit is four slider values, saved in the database. The edited photo is made
from the original whenever it is needed: small copies for the page, and one at
full size when you save it to your phone.
"""
import io
import json
import sqlite3
from pathlib import Path

from PIL import Image, ImageOps

from .features import open_small
from .match import EDITS, apply_edits
from .style import STYLE, measure_style

LIMIT = 5.0  # the strongest edit, in the same steps the suggestions use


def edits_of(con: sqlite3.Connection, photo_id: int) -> dict[str, float]:
    row = con.execute("SELECT sliders FROM edits WHERE photo_id = ?", (photo_id,)).fetchone()
    return json.loads(row["sliders"]) if row else {}


def save_edits(con: sqlite3.Connection, photo_id: int, edits: dict[str, float], copy: Path | None = None) -> None:
    """Save the edits and how the photo looks with them. No edits means the original.
    `copy` is a smaller copy of the photo, which is much quicker to open."""
    edits = {name: round(max(-LIMIT, min(LIMIT, edits[name])), 2) for name in EDITS if edits.get(name)}
    if not edits:
        con.execute("DELETE FROM edits WHERE photo_id = ?", (photo_id,))
        return
    path = copy or con.execute("SELECT path FROM photos WHERE id = ?", (photo_id,)).fetchone()["path"]
    style = measure_style(apply_edits(open_small(path), edits))
    con.execute("INSERT OR REPLACE INTO edits (photo_id, sliders, style) VALUES (?, ?, ?)",
                (photo_id, json.dumps(edits), json.dumps({name: style[name] for name in STYLE})))


def full_size(path: Path, edits: dict[str, float]) -> bytes:
    """The edited photo as a JPEG with every pixel, its colors, date and place."""
    with Image.open(path) as im:
        profile = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
        exif = im.getexif()
        im = im.convert("RGB")
    out = io.BytesIO()
    apply_edits(im, edits).save(out, "JPEG", quality=95, subsampling=0, icc_profile=profile, exif=exif)
    return out.getvalue()
