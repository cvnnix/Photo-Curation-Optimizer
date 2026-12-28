"""Read one photo: its metadata, and simple measurements of its pixels."""
import math
from datetime import datetime

import numpy as np
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()  # lets Pillow open iPhone HEIC files

EXIF_IFD, GPS_IFD = 0x8769, 0x8825
MAKE, MODEL, DATETIME = 0x010F, 0x0110, 0x0132
DATETIME_ORIGINAL, USER_COMMENT = 0x9003, 0x9286


def read_photo(path) -> tuple[dict, dict]:
    """Return (metadata, features) of a file or its bytes. Raises if it is not a readable image."""
    with Image.open(path) as im:
        exif = im.getexif()
        details = exif.get_ifd(EXIF_IFD)
        meta = {
            "format": im.format or "unknown",
            "taken_at": _taken_at(exif, details),
            "camera": _camera(exif),
            **_location(exif.get_ifd(GPS_IFD)),
        }
        # draft() decodes big JPEGs at reduced size, which is much faster.
        full_size = im.size
        im.draft("RGB", (1024, 1024))
        small = ImageOps.exif_transpose(im)
        turned = exif.get(0x0112, 1) in (5, 6, 7, 8) and small.size != im.size
        small = small.convert("RGB")
        small.thumbnail((512, 512))
    meta["width"], meta["height"] = full_size[::-1] if turned else full_size
    feats = measure(small)
    feats["screenshot"] = int(is_screenshot(getattr(path, "name", ""), meta, details.get(USER_COMMENT)))
    return meta, feats


def open_small(source, size: int = 512) -> Image.Image:
    """Open a photo upright and shrunk to at most size x size."""
    with Image.open(source) as im:
        im.draft("RGB", (size, size))
        small = ImageOps.exif_transpose(im).convert("RGB")
        small.thumbnail((size, size))
        return small


def measure(im: Image.Image) -> dict:
    rgb = np.asarray(im, dtype=np.float32) / 255
    grey = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    saturation = np.where(high > 0, (high - low) / np.maximum(high, 1e-6), 0)
    return {
        "sharpness": sharpness(grey),
        "brightness": float(grey.mean()),
        "contrast": float(grey.std()),
        "saturation": float(saturation.mean()),
        "warmth": float((rgb[..., 0] - rgb[..., 2]).mean()),
        "dhash": dhash(im),
    }


def sharpness(grey: np.ndarray, tiles: int = 4) -> float:
    """Edge strength in the sharpest part of the photo.

    Using the best tiles, not the average, means a portrait with a soft
    background still counts as sharp.
    """
    if min(grey.shape) < tiles * 3:
        return 0.0
    g = grey * 255
    edges = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
             - 4 * g[1:-1, 1:-1])
    scores = [tile.var() for row in np.array_split(edges, tiles)
              for tile in np.array_split(row, tiles, axis=1)]
    return float(np.mean(sorted(scores)[-3:]))


def dhash(im: Image.Image) -> str:
    """A 64-bit fingerprint: is each cell brighter than the one to its right?"""
    cells = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = (cells[:, :-1] > cells[:, 1:]).flatten()
    return np.packbits(bits).tobytes().hex()


def is_screenshot(name: str, meta: dict, comment) -> bool:
    if isinstance(comment, bytes):
        comment = comment.decode("ascii", "ignore")
    if "screenshot" in f"{name} {comment or ''}".lower().replace(" ", ""):
        return True
    # iPhone screenshots are phone-shaped PNGs with no camera recorded.
    ratio = max(meta["width"], meta["height"]) / min(meta["width"], meta["height"])
    return meta["format"] == "PNG" and not meta["camera"] and 1.7 < ratio < 2.3


def _taken_at(exif, details) -> str | None:
    for raw in (details.get(DATETIME_ORIGINAL), exif.get(DATETIME)):
        try:
            return datetime.strptime(str(raw).strip("\0 "), "%Y:%m:%d %H:%M:%S").isoformat()
        except ValueError:
            continue
    return None


def _camera(exif) -> str | None:
    parts = [str(exif.get(tag, "")).strip("\0 ") for tag in (MAKE, MODEL)]
    return " ".join(p for p in parts if p) or None


def _location(gps) -> dict:
    nowhere = {"latitude": None, "longitude": None}
    try:
        lat, lon = (sum(float(x) / 60 ** i for i, x in enumerate(gps[tag])) for tag in (2, 4))
        lat, lon = (-lat if gps.get(1) == "S" else lat), (-lon if gps.get(3) == "W" else lon)
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return nowhere
    if not (math.isfinite(lat) and math.isfinite(lon) and abs(lat) <= 90 and abs(lon) <= 180):
        return nowhere
    return {"latitude": lat, "longitude": lon}
