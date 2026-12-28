"""Commands:  python -m photodump scan FOLDER   |   python -m photodump serve"""
import argparse
import socket
from pathlib import Path

import segno
import uvicorn

from .db import connect
from .scan import check, scan
from .web import create_app, load_key


def lan_address() -> str:
    """This PC's address on the Wi-Fi. No data is sent."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(prog="photodump")
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="where the database and previews are kept (default: data)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan", help="load a folder of photos").add_argument("folder", type=Path)
    commands.add_parser("serve", help="open the page for your phone").add_argument(
        "--port", type=int, default=8000)
    args = parser.parse_args()

    if args.command == "scan":
        con = connect(args.data)
        try:
            counts = scan(con, args.folder, lambda done, total: print(
                f"\r{done} of {total}", end="", flush=True))
        except OSError as error:
            raise SystemExit(f"Could not scan: {error}")
        print()
        for name, count in counts.items():
            print(f"{count:6}  {name.replace('_', ' ')}")
        print("\nChecks")
        for name, count in check(con).items():
            print(f"{count:6}  {name}")
        flags = con.execute("SELECT flag, COUNT(*) FROM flags JOIN photos ON id = photo_id "
                            "WHERE missing = 0 GROUP BY flag")
        print("\nFlagged")
        for flag, count in flags:
            print(f"{count:6}  {flag}")
        if counts["not_downloaded"]:
            print("\nSome photos are still only in iCloud. In File Explorer, right-click them, "
                  "choose 'Always keep on this device', then scan again.")
        if counts["failed"]:
            print("\nSome files could not be read. See the scan_errors table.")
        con.close()
    else:
        link = f"http://{lan_address()}:{args.port}/?key={load_key(args.data)}"
        segno.make(link).terminal(compact=True)
        print(f"Scan the code with your iPhone camera, or open:\n{link}\n\nPress Ctrl+C to stop.")
        uvicorn.run(create_app(args.data), host="0.0.0.0", port=args.port,
                    log_level="warning", access_log=False)


if __name__ == "__main__":
    main()
