"""Runs real copies of the app and updates them from a stand-in for GitHub."""
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from photodump.db import connect
from photodump.web import load_key

APP = Path(__file__).resolve().parent.parent
NEW = "b" * 40


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def github():
    """Serves one commit and its zip, from a dict of changed files."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/latest":
                body = json.dumps({"sha": NEW, "commit": {"message": "Better covers\n\nDetails"}}).encode()
            else:
                body = server.zip
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()


@pytest.fixture
def running(tmp_path, github, request):
    """The app, installed in its own folder and started by the launcher."""
    app, data, port = tmp_path / "app folder", tmp_path / "data", free_port()
    base = f"http://127.0.0.1:{github.server_port}"
    shutil.copytree(APP / "photodump", app / "photodump", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(APP / "requirements.txt", app)
    source = app / "photodump" / "update.py"
    text = source.read_text("utf-8")
    text = text.replace('f"https://api.github.com/repos/{REPOSITORY}/commits/main"', f'"{base}/latest"')
    text = text.replace('f"https://codeload.github.com/{REPOSITORY}/zip/"', f'"{base}/zip/"')
    assert text.count(base) == 2
    source.write_text(text, "utf-8")
    (app / "photodump" / "version.txt").write_text("a" * 40)
    (app / "photodump" / "gone.py").write_text("# removed in the new version")
    (app / "my notes.txt").write_text("mine")

    con = connect(data)
    con.execute("INSERT INTO aesthetics (name) VALUES ('Quiet evenings')")
    con.commit()
    con.close()
    key = load_key(data)

    def release(changes=None, sha=NEW):
        files = {f.relative_to(app).as_posix(): f.read_bytes() for f in app.rglob("*") if f.is_file()
                 and not {"__pycache__", ".update", ".venv"} & set(f.parts) and f.name not in ("gone.py", "my notes.txt")}
        files |= {"photodump/version.txt": sha.encode()}
        files |= {name: text.encode() for name, text in (changes or {}).items()}
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            for name, content in files.items():
                z.writestr(f"photo-curation-optimizer-{sha}/{name}", content)
        github.zip = out.getvalue()

    def call(method, path):
        request = urllib.request.Request(f"http://127.0.0.1:{port}{path}?key={key}", method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as error:
            return json.load(error)

    def wait_for(done):
        for _ in range(1200):
            try:
                state = call("GET", "/api/version")
                if done(state):
                    return state
            except OSError:
                pass
            time.sleep(0.5)
        pytest.fail("the app did not come back")

    arguments, log = ["--data", str(data), "--port", str(port), "serve"], tmp_path / "window.txt"
    if getattr(request, "param", None) == "double-click file":
        for file in APP.glob("*.bat"):
            shutil.copy(file, app)
        command = ["cmd", "/c", "Start photo dump.bat", *arguments]
    else:
        command = [sys.executable, "-m", "photodump.launch", *arguments]
    process = subprocess.Popen(command, cwd=app, stdin=subprocess.DEVNULL, stdout=log.open("wb"),
                               stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    app_is = type("Running", (), dict(app=app, data=data, release=staticmethod(release), call=staticmethod(call),
                                      wait_for=staticmethod(wait_for), github=github, port=port, log=log,
                                      process=process))
    wait_for(lambda s: s["version"] == "a" * 40)
    yield app_is
    # Stop the app itself; the launcher follows.
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
    else:
        subprocess.run(["pkill", "-f", str(data)])
    process.wait(20)


def test_update_replaces_the_app_and_keeps_your_data(running):
    running.release({"photodump/extra.py": "# new file"})
    answer = running.call("POST", "/api/update")
    assert answer == {"restarting": True, "version": NEW, "title": "Better covers"}
    state = running.wait_for(lambda s: s["result"])
    assert state == {"version": NEW, "result": {"ok": True, "text": "Updated."}}
    assert [a["name"] for a in running.call("GET", "/api/aesthetics")] == ["Quiet evenings"]
    code = running.app / "photodump"
    assert (code / "extra.py").exists() and not (code / "gone.py").exists()
    assert (running.app / "my notes.txt").read_text() == "mine"
    assert running.call("POST", "/api/update") == {"restarting": False}


@pytest.mark.parametrize("broken", [
    {"photodump/web.py": "this is not python"},                         # caught before the switch
    {"photodump/db.py": None},                                          # starts, but loses a table
    {"photodump/__main__.py": "def main():\n    raise SystemExit(3)\n\nif __name__ == '__main__':\n    main()\n"},
])
def test_broken_update_goes_back(running, broken):
    if "photodump/db.py" in broken:
        good = (running.app / "photodump" / "db.py").read_text("utf-8")
        broken = {"photodump/db.py": good.replace("    upgrade(con)\n",
                                                  "    con.execute('DROP TABLE IF EXISTS aesthetics')\n", 1)}
    before = {f: f.read_bytes() for f in (running.app / "photodump").glob("*.*")}
    running.release(broken)
    assert running.call("POST", "/api/update")["restarting"]
    state = running.wait_for(lambda s: s["result"])
    assert state["version"] == "a" * 40 and not state["result"]["ok"]
    assert {f: f.read_bytes() for f in (running.app / "photodump").glob("*.*")} == before
    assert [a["name"] for a in running.call("GET", "/api/aesthetics")] == ["Quiet evenings"]


def test_bad_downloads_change_nothing(running):
    running.github.zip = b"not a zip"
    assert "damaged" in running.call("POST", "/api/update")["detail"]
    running.release(sha="c" * 40)
    assert "version I asked for" in running.call("POST", "/api/update")["detail"]
    running.github.shutdown()
    running.github.server_close()
    assert "couldn't reach GitHub" in running.call("POST", "/api/update")["detail"]
    assert running.call("GET", "/api/version") == {"version": "a" * 40, "result": None}


def test_power_cut_during_an_update_is_repaired(tmp_path, monkeypatch):
    from photodump import launch
    old = tmp_path / ".update" / "old" / "photodump"
    old.mkdir(parents=True)
    (old / "web.py").write_text("old")
    (tmp_path / "photodump").mkdir()
    (tmp_path / "photodump" / "web.py").write_text("half new")
    switching = tmp_path / ".update" / "switching"
    switching.touch()
    for name, value in (("APP", tmp_path), ("OLD", old.parent), ("SWITCHING", switching)):
        monkeypatch.setattr(launch, name, value)
    monkeypatch.setattr(launch, "start", lambda args: type("Child", (), {"wait": lambda self: 0})())
    assert launch.main(["start"]) == 0
    assert (tmp_path / "photodump" / "web.py").read_text() == "old" and not switching.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
@pytest.mark.parametrize("running", ["double-click file"], indirect=True)
def test_double_click_file_survives_being_updated(running):
    start = "Start photo dump.bat"
    longer = "rem a longer file\r\n" * 40 + (running.app / start).read_bytes().decode()
    packages = (running.app / "requirements.txt").read_text() + "\ncolorama\n"
    running.release({start: longer, "requirements.txt": packages})
    assert running.call("POST", "/api/update")["restarting"]
    assert running.wait_for(lambda s: s["result"])["version"] == NEW
    assert (running.app / start).read_bytes().decode() == longer
    assert (running.app / ".venv" / "installed.txt").read_bytes() == packages.encode()
    # Stop only the app. The window should end cleanly, not run half a line of the new file.
    found = subprocess.run(["netstat", "-ano"], capture_output=True, text=True).stdout.splitlines()
    for line in found:
        if f":{running.port} " in line and "LISTENING" in line:
            subprocess.run(["taskkill", "/F", "/PID", line.split()[-1]], capture_output=True)
    running.process.wait(30)
    window = running.log.read_text("utf-8", errors="replace")
    assert "Updated." in window and "not recognized" not in window, window
