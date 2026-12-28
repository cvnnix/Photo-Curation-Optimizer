"""Photos sent from the phone.

Each one is saved in its own folder on the PC, then a background worker gives
it the same checks and measurements as every scanned photo. The phone can ask
whether the worker is done, so nothing is lost if the screen turns off.
"""
import hashlib
import re
import threading
from io import BytesIO
from pathlib import Path

from PIL import Image

from .db import connect
from .model import NAME, ImageModel
from .scan import measure_looks, scan

FOLDER = "added photos"   # inside the data folder
ENDINGS = {"JPEG": ".jpg", "MPO": ".jpg", "PNG": ".png", "HEIF": ".heic", "WEBP": ".webp"}


class Uploads:
    def __init__(self, data_dir: Path):
        self.data_dir, self.folder = data_dir, data_dir / FOLDER
        self.lock = threading.Lock()
        self.working = self.again = False
        self.problem = None

    def add(self, data: bytes, name: str) -> str:
        """Save one photo and return its file name. The same photo is saved once."""
        with Image.open(BytesIO(data)) as im:
            im.load()  # a cut-off file fails here
            ending = ENDINGS.get(im.format)
        if not ending:
            raise ValueError("not a photo type the app can read")
        # iPhones call every new picture "image.jpg", so add a fingerprint.
        fingerprint = hashlib.sha256(data).hexdigest()[:12]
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
