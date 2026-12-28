"""Photos sent from the phone.

Each one is saved in its own folder on the PC, then a background worker gives
it the same checks and measurements as every scanned photo. The phone can ask
whether the worker is done, so nothing is lost if the screen turns off.
"""
import hashlib
import re
import threading
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

from .db import connect
from .features import read_photo
from .flags import SAME_SHOT_BITS
from .model import NAME, ImageModel
from .scan import measure_looks, scan

FOLDER = "added photos"   # inside the data folder
ENDINGS = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "HEIF": ".heic", "WEBP": ".webp"}
NEW_RUN = 30  # seconds of silence before the next photo counts as a new run


def _fingerprint(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


class Uploads:
    def __init__(self, data_dir: Path):
        self.data_dir, self.folder = data_dir, data_dir / FOLDER
        self.lock = threading.Lock()
        self.working = self.again = False
        self.problem = None
        self.in_library = set()  # photos from the iPhone that you already had
        self.run = {"new": 0, "known": 0, "failed": 0, "at": 0.0}

    def receive(self, data: bytes) -> str:
        """Take one photo from the iPhone Shortcut, which sends every recent one each time.

        Returns "new", "known" (you already have it) or "failed"."""
        try:
            result = self._take(data)
        except Exception:
            result = "failed"
        with self.lock:
            if time.time() - self.run["at"] > NEW_RUN:
                self.run = {"new": 0, "known": 0, "failed": 0}
            self.run = {**self.run, result: self.run[result] + 1, "at": time.time()}
        return result

    def _take(self, data: bytes) -> str:
        fingerprint = _fingerprint(data)
        if fingerprint in self.in_library or any(self.folder.glob(f"*-{fingerprint}.*")):
            return "known"
        if self._have(data):
            self.in_library.add(fingerprint)
            return "known"
        self.add(data, "iphone")
        return "new"

    def _have(self, data: bytes) -> bool:
        """Is this photo in the library already, for example copied over by cable?

        The files can differ, so compare the time, the size and the picture."""
        meta, feats = read_photo(BytesIO(data))
        if not meta["taken_at"]:
            return False
        con = connect(self.data_dir)
        try:
            rows = con.execute("""
                SELECT f.dhash, f.brightness, f.warmth FROM photos p JOIN features f ON f.photo_id = p.id
                WHERE p.missing = 0 AND p.taken_at = ? AND p.width = ? AND p.height = ?""",
                (meta["taken_at"], meta["width"], meta["height"])).fetchall()
        finally:
            con.close()
        return any((int(r["dhash"], 16) ^ int(feats["dhash"], 16)).bit_count() <= SAME_SHOT_BITS
                   and max(abs(r[k] - feats[k]) for k in ("brightness", "warmth")) < 0.03 for r in rows)

    def add(self, data: bytes, name: str) -> str:
        """Save one photo and return its file name. The same photo is saved once."""
        with Image.open(BytesIO(data)) as im:
            im.load()  # a cut-off file fails here
            ending = ENDINGS.get(im.format)
        if not ending:
            raise ValueError("not a photo type the app can read")
        # iPhones call every new picture "image.jpg", so add a fingerprint.
        fingerprint = _fingerprint(data)
        self.folder.mkdir(parents=True, exist_ok=True)
        for same in self.folder.glob(f"*-{fingerprint}.*"):
            if same.suffix == ending:
                return same.name
        stem = re.sub(r"[^\w-]+", "_", Path(name.replace("\\", "/")).stem)[:40] or "photo"
        file = self.folder / f"{stem}-{fingerprint}{ending}"
        part = file.with_suffix(".part")
        part.write_bytes(data)
        part.replace(file)
        with self.lock:
            self.again = True
            if not self.working:
                self.working, self.problem = True, None
                threading.Thread(target=self._work, daemon=True).start()
        return file.name

    def _work(self) -> None:
        model = None
        while True:
            with self.lock:
                if not self.again:
                    self.working = False
                    return
                self.again = False
            try:
                con = connect(self.data_dir)
                try:
                    scan(con, self.folder)
                    file = self.data_dir / "model" / f"{NAME}.npz"
                    if model is None and file.exists():
                        model = ImageModel(file)
                    measure_looks(con, model)
                finally:
                    con.close()
            except Exception as error:
                print(f"\nCould not check the photos from your phone: {type(error).__name__}: {error}")
                self.problem = "Your photos are saved on your PC, but checking them failed. Start the app again to retry."
