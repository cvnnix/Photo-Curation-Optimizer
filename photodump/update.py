"""Get the newest version of the app from its GitHub repository.

This only downloads and checks it. `launch.py` puts it in place once the app
has stopped.
"""
import json
import shutil
import ssl
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import certifi

from .launch import APP, NEW, RESULT

REPOSITORY = "cvnnix/photo-curation-optimizer"  # the only place updates come from
LATEST = f"https://api.github.com/repos/{REPOSITORY}/commits/main"
DOWNLOAD = f"https://codeload.github.com/{REPOSITORY}/zip/"
MAX_BYTES = 50 * 2 ** 20


class UpdateError(Exception):
    """The message is written for the person using the app."""


def version(folder: Path = APP) -> str | None:
    """The commit this copy came from, or None in a git clone."""
    file = folder / "photodump" / "version.txt"
    text = file.read_text().strip() if file.exists() else ""
    return text if len(text) == 40 else None


def last_result() -> dict | None:
    """How the last update went, or None if one is still under way."""
    return json.loads(RESULT.read_text("utf-8")) if RESULT.exists() else None


def _get(url: str) -> bytes:
    secure = ssl.create_default_context()
    secure.load_verify_locations(certifi.where())  # Windows may not have GitHub's certificate yet
    request = urllib.request.Request(url, headers={"User-Agent": "photo-curation-optimizer"})
    try:
        with urllib.request.urlopen(request, timeout=30, context=secure) as r:
            data = r.read(MAX_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code in (403, 429):
            raise UpdateError("GitHub is limiting requests from your network. Try again in an hour.")
        raise UpdateError(f"GitHub answered with error {error.code}. Try again later.")
    except OSError:
        raise UpdateError("Your PC couldn't reach GitHub. Check its internet connection, then try again.")
    if len(data) > MAX_BYTES:
        raise UpdateError("The download was larger than expected, so nothing was changed.")
    return data


def latest() -> dict:
    commit = json.loads(_get(LATEST))
    return {"version": commit["sha"], "title": commit["commit"]["message"].splitlines()[0]}


def fetch(wanted: str) -> None:
    """Unpack that version next to the app, ready for the launcher."""
    data = _get(DOWNLOAD + wanted)
    shutil.rmtree(NEW.parent / "unpacked", ignore_errors=True)
    try:
        with zipfile.ZipFile(BytesIO(data)) as z:
            z.extractall(NEW.parent / "unpacked")  # refuses paths outside this folder
        [folder] = (NEW.parent / "unpacked").iterdir()
    except (zipfile.BadZipFile, ValueError):
        raise UpdateError("The download was damaged, so nothing was changed. Try again.")
    if version(folder) != wanted:
        raise UpdateError("The download wasn't the version I asked for, so nothing was changed.")
    if NEW.exists():
        shutil.rmtree(NEW)
    folder.rename(NEW)
    RESULT.unlink(missing_ok=True)
