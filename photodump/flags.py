"""The clean-up rules: decide which photos to hide by default.

The three numbers below are starting guesses. Adjust them after looking at
your own photos, then scan again: only the flags are recalculated.
"""
import sqlite3
from datetime import datetime

import numpy as np

BLURRY_BELOW = 40.0       # sharpness under this is flagged as blurry
SAME_SHOT_BITS = 4        # fingerprints this close are the same picture
BURST_BITS = 14           # looser limit for photos taken moments apart
BURST_SECONDS = 60
MAX_COLOR_GAP = 0.12      # brightness/warmth must also agree


def rebuild_flags(con: sqlite3.Connection) -> None:
    con.execute("DELETE FROM flags")
    con.execute("INSERT INTO flags (photo_id, flag) "
                "SELECT photo_id, 'blurry' FROM features WHERE sharpness < ? AND screenshot = 0",
                (BLURRY_BELOW,))
    con.execute("INSERT INTO flags (photo_id, flag) "
                "SELECT photo_id, 'screenshot' FROM features WHERE screenshot = 1")
    rows = con.execute("""
        SELECT p.id, p.taken_at, p.width * p.height AS pixels,
               f.sharpness, f.dhash, f.brightness, f.warmth
        FROM photos p JOIN features f ON f.photo_id = p.id
        WHERE p.missing = 0 AND f.screenshot = 0
        ORDER BY f.sharpness DESC, pixels DESC, p.id""").fetchall()
    con.executemany("INSERT INTO flags (photo_id, flag, similar_to) VALUES (?, 'similar', ?)",
                    find_similar(rows))


def find_similar(rows) -> list[tuple[int, int]]:
    """Pair each near-duplicate with the photo to keep instead.

    Rows arrive sharpest first. Each photo is either close to one we already
    kept (a duplicate) or becomes a kept photo itself. Comparing only with kept
    photos stops a chain of small changes from merging different pictures.
    """
    n = len(rows)
    if n == 0:
        return []
    hashes = np.array([int(r["dhash"], 16) for r in rows], dtype=np.uint64)
    times = np.array([_seconds(r["taken_at"]) for r in rows])
    color = np.array([(r["brightness"], r["warmth"]) for r in rows])
    kept = np.zeros(n, dtype=bool)
    pairs = []
    for i, row in enumerate(rows):
        k = np.flatnonzero(kept)
        bits = np.bitwise_count(hashes[k] ^ hashes[i])
        burst = np.abs(times[k] - times[i]) <= BURST_SECONDS  # False if a time is unknown
        close = (bits <= np.where(burst, BURST_BITS, SAME_SHOT_BITS)) & (
            np.abs(color[k] - color[i]).max(axis=1) <= MAX_COLOR_GAP)
        if close.any():
            best = k[close][np.argmin(bits[close])]
            pairs.append((row["id"], rows[best]["id"]))
        else:
            kept[i] = True
    return pairs


def _seconds(taken_at: str | None) -> float:
    if not taken_at:
        return float("nan")
    return (datetime.fromisoformat(taken_at) - datetime(1970, 1, 1)).total_seconds()
