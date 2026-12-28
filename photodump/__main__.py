"""Commands:

    python -m photodump start          load new photos, then start the page
    python -m photodump add            choose a folder of photos and load it
    python -m photodump scan FOLDER    load a folder without starting the page
    python -m photodump serve          start the page without loading anything

The double-click files run these through `photodump.launch`, which adds updates.
"""
import argparse
import os
import socket
import sqlite3
from pathlib import Path

import segno
import uvicorn

from .db import connect
from .launch import APP, DATA, PORT, RESTART
from .model import ImageModel, download
from .scan import check, measure_looks, scan
from .uploads import FOLDER
from .web import create_app, load_key, prepare_previews


def main() -> None:
    parser = argparse.ArgumentParser(prog="photodump")
    parser.add_argument("--data", type=Path, default=DATA,
                        help=f"where the database and previews are kept (default: {DATA})")
    parser.add_argument("--port", type=int, default=PORT)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start", help="load new photos, then open the page")
    commands.add_parser("add", help="choose another folder of photos, then open the page")
    commands.add_parser("scan", help="load a folder of photos").add_argument("folder", type=Path)
    commands.add_parser("serve", help="open the page for your phone")
    args = parser.parse_args()

    if args.command != "scan" and port_in_use(args.port):
        raise SystemExit("The app is already running in another window. Close that window first.")
    if args.data == DATA:
        bring_old_data(DATA, [APP.parent, APP.parent.parent, Path.home() / "Downloads",
                              Path.home() / "Desktop"])
    con = connect(args.data)
    if args.command == "scan":
        folders = [args.folder]
    elif args.command == "serve":
        folders = []
    else:
        folders = known_folders(con)
        if (args.data / FOLDER).is_dir():  # photos sent from the phone
            folders.append((args.data / FOLDER).resolve())
        if args.command == "add" or not folders:
            chosen = choose_folder()
            if chosen:
                folders.append(chosen)
            elif not folders:
                raise SystemExit("No folder chosen, so there is nothing to show yet.")
    for folder in dict.fromkeys(folders):
        load(con, folder)
    if folders:
        measure(con, args.data)
        summary(con)
    con.close()
    if args.command != "scan":
        serve(args.data, args.port)


def bring_old_data(target: Path, places: list[Path]) -> None:
    """The first version kept its data inside the app's folder. Copy it once."""
    if (target / "photos.db").exists():
        return
    found = {p.resolve() for place in places if place.is_dir()
             for pattern in ("data", "*/data", "*/*/data") for p in _glob(place, pattern)
             if (p / "photos.db").is_file() and (p / "key.txt").is_file()}
    if not found:
        return
    old = max(found, key=lambda p: max(f.stat().st_mtime for f in p.glob("photos.db*")))
    print(f"Copying your photos list and choices from {old}")
    target.mkdir(parents=True, exist_ok=True)
    (target / "key.txt").write_text((old / "key.txt").read_text())  # keeps your phone's icon working
    part = target / "photos.db.part"
    part.unlink(missing_ok=True)
    source, copy = sqlite3.connect(old / "photos.db"), sqlite3.connect(part)
    source.backup(copy)
    source.close()
    copy.close()
    part.replace(target / "photos.db")


def _glob(place: Path, pattern: str) -> list[Path]:
    try:
        return list(place.glob(pattern))
    except OSError:
        return []


def known_folders(con) -> list[Path]:
    rows = con.execute("SELECT folder FROM scans GROUP BY folder ORDER BY MIN(id)")
    return [Path(r["folder"]) for r in rows if Path(r["folder"]).is_dir()]


def choose_folder() -> Path | None:
    print("Choose the folder with your photos in the window that opens.")
    try:
        import tkinter
        from tkinter import filedialog
        window = tkinter.Tk()
        window.withdraw()
        window.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Choose a folder of photos", parent=window)
        window.destroy()
    except Exception:  # no window system: ask in the terminal instead
        chosen = input("Folder path: ").strip().strip('"')
    return Path(chosen) if chosen else None


def load(con, folder: Path) -> None:
    print(f"\nLoading {folder}")
    try:
        counts = scan(con, folder, show_progress)
    except OSError as error:
        print(f"Could not load this folder: {error}")
        return
    print("\n" + ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in counts.items() if n))
    if counts["not_downloaded"]:
        print("Some photos are still only in iCloud. In File Explorer, right-click them, "
              "choose 'Always keep on this device', then start again.")
    if counts["failed"]:
        print("Some files could not be read. See the scan_errors table.")


def measure(con, data: Path) -> None:
    model = None
    try:
        if not any((data / "model").glob("*.npz")):
            print("\nDownloading the image model. This happens once and is about 360 MB.")
        file = download(data / "model", lambda done, total: show_progress(done >> 20, total >> 20, " MB"))
        model = ImageModel(file)
    except Exception as error:
        print(f"\nCould not get the image model ({error}). Matching will use color and "
              "clutter only for now, and will try again next time.")
    print("\nMeasuring how your photos look")
    failed = measure_looks(con, model, show_progress)
    print(f"\n{failed} could not be measured" if failed else "\nDone")


def summary(con) -> None:
    print("\nIn your library")
    print(f"{con.execute('SELECT COUNT(*) FROM photos WHERE missing = 0').fetchone()[0]:6}  photos")
    print(f"{con.execute('SELECT COUNT(*) FROM clean_photos').fetchone()[0]:6}  in the clean set")
    for flag, count in con.execute("SELECT flag, COUNT(*) FROM flags JOIN photos ON id = photo_id "
                                   "WHERE missing = 0 GROUP BY flag"):
        print(f"{count:6}  flagged {flag}")
    for name, count in check(con).items():
        print(f"{count:6}  {name}")


def show_progress(done: int, total: int, unit: str = "") -> None:
    print(f"\r{done} of {total}{unit}   ", end="", flush=True)


def lan_address() -> str:
    """This PC's address on the Wi-Fi. No data is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def serve(data: Path, port: int) -> None:
    link = f"http://{lan_address()}:{port}/?key={load_key(data)}"
    print()
    segno.make(link).terminal(compact=True)
    print(f"Scan the code with your iPhone camera, or open:\n{link}\n\n"
          "Keep this window open while you use the app. Close it to stop.")
    prepare_previews(data)
    restarting = False

    def restart():
        nonlocal restarting
        restarting = server.should_exit = True

    launched = "PHOTODUMP_LAUNCHED" in os.environ
    app = create_app(data, restart if launched else None)
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning",
                                           access_log=False, timeout_graceful_shutdown=5))
    server.run()
    if restarting:
        os._exit(RESTART)  # don't wait for previews still being made


if __name__ == "__main__":
    main()
