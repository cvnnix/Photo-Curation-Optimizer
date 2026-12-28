"""Runs the app, and switches it to a new version when it asks for that.

    python -m photodump.launch start       (or add, serve)

The app can't replace itself while it runs, so this small program starts it and
waits. If the app stops with the code RESTART, a new version is waiting in
.update/new. It is tried out first, then put in place and started. If anything
goes wrong, the old version and database come back.

Only the standard library is used here, so any package can be replaced.
"""
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

APP = Path(__file__).resolve().parent.parent
UPDATE = APP / ".update"
NEW, OLD = UPDATE / "new", UPDATE / "old"
RESULT = UPDATE / "result.json"
SWITCHING = UPDATE / "switching"   # exists only while files are being replaced
DATA = Path.home() / "photo-dump-data"  # outside the app, so updates never touch it
PORT = 8000
RESTART = 75
COMMANDS = {"start", "add", "scan", "serve"}
SECONDS_TO_START = 180


def main(args: list[str]) -> int:
    if SWITCHING.exists():  # the PC went off in the middle of an update
        put_in_place(OLD)
        SWITCHING.unlink()
    child = start(args)
    while (code := child.wait()) == RESTART:
        # Photos were loaded a moment ago, so just open the page again.
        args = ["serve" if a in COMMANDS else a for a in args]
        child = switch(args)
    return code


def start(args: list[str]) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-m", "photodump", *args], cwd=APP,
                            env={**os.environ, "PHOTODUMP_LAUNCHED": "1"})


def option(args: list[str], name: str, default):
    for i, a in enumerate(args):
        if a == name:
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return default


def switch(args: list[str]) -> subprocess.Popen:
    """Move to the version in NEW, or come back to the current one."""
    data, port = Path(option(args, "--data", DATA)), int(option(args, "--port", PORT))
    child = None
    print("\nUpdating the app. Keep this window open.", flush=True)
    try:
        new_packages = _bytes(NEW / "requirements.txt") != _bytes(APP / "requirements.txt")
        if new_packages:
            run("-m", "pip", "install", "--disable-pip-version-check", "-r", "requirements.txt")
        run("-B", "-c", "import photodump.__main__, photodump.launch")
        copy_database(data / "photos.db", data / "photos-before-update.db")
        keep_old()
        SWITCHING.touch()
        put_in_place(NEW)
        child = start(args)
        wait_until_ready(child, data, port)
    except Exception as error:
        print(f"The update did not work, so the old version is coming back. ({error})", flush=True)
        if child:
            child.kill()
            child.wait()
        if SWITCHING.exists():
            put_in_place(OLD)
            copy_database(data / "photos-before-update.db", data / "photos.db")
        finish({"ok": False, "text": "The new version didn't start properly, so your old version is "
                                     "back. Nothing was lost."})
        return start(args)
    installed = Path(sys.prefix) / "installed.txt"  # what the double-click file compares
    if new_packages and installed.exists():
        shutil.copyfile(APP / "requirements.txt", installed)
    finish({"ok": True, "text": "Updated."})
    print("Updated.", flush=True)
    return child


def finish(result: dict) -> None:
    SWITCHING.unlink(missing_ok=True)
    shutil.rmtree(NEW, ignore_errors=True)
    part = RESULT.with_suffix(".part")
    part.write_text(json.dumps(result), "utf-8")
    part.replace(RESULT)


def run(*command: str) -> None:
    """Run Python inside the new version's folder."""
    subprocess.run([sys.executable, *command], cwd=NEW, check=True, timeout=1200)


def _bytes(file: Path) -> bytes | None:
    return file.read_bytes() if file.exists() else None


def _files(folder: Path) -> list[Path]:
    return [f.relative_to(folder) for f in folder.rglob("*")
            if f.is_file() and "__pycache__" not in f.parts]


def keep_old() -> None:
    """Copy everything the new version is about to replace."""
    shutil.rmtree(OLD, ignore_errors=True)
    OLD.mkdir(parents=True)
    for entry in NEW.iterdir():
        here = APP / entry.name
        if here.is_dir():
            shutil.copytree(here, OLD / entry.name, ignore=shutil.ignore_patterns("__pycache__"))
        elif here.exists():
            shutil.copyfile(here, OLD / entry.name)


def put_in_place(source: Path) -> None:
    """Make the app's folder match `source`. Everything else there is left alone."""
    for file in _files(source):
        new, target = (source / file).read_bytes(), APP / file
        if _bytes(target) != new:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            part.write_bytes(new)
            part.replace(target)
    for folder in (d for d in source.iterdir() if d.is_dir()):
        for file in _files(APP / folder.name):
            if not (folder / file).exists():
                (APP / folder.name / file).unlink()
        for cache in list((APP / folder.name).rglob("__pycache__")):
            shutil.rmtree(cache, ignore_errors=True)


def copy_database(source: Path, target: Path) -> None:
    if not source.exists():
        return
    a, b = sqlite3.connect(source), sqlite3.connect(target)
    try:
        a.backup(b)
    finally:
        a.close()
        b.close()


def wait_until_ready(child: subprocess.Popen, data: Path, port: int) -> None:
    """Ready means the page and your photos and aesthetics all load."""
    key = (data / "key.txt").read_text().strip()
    direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + SECONDS_TO_START
    while True:
        if child.poll() is not None:
            raise RuntimeError("it stopped right after starting")
        try:
            for path in ("/", "/api/photos", "/api/aesthetics"):
                direct.open(f"http://127.0.0.1:{port}{path}?key={key}", timeout=20).close()
            return
        except urllib.error.HTTPError:
            raise  # it runs, but something in it is broken
        except OSError:
            if time.monotonic() > deadline:
                raise RuntimeError("it took too long to start")
            time.sleep(0.5)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except KeyboardInterrupt:
        sys.exit(1)
