import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter
from pillow_heif import register_heif_opener

from photodump import scan as scan_module
from photodump.db import connect
from photodump.scan import check, scan
from photodump.web import create_app, load_key

register_heif_opener()


def picture(seed, size=(800, 600)):
    """Random blobs plus fine texture: sharp, and different for every seed."""
    rng = np.random.default_rng(seed)
    base = Image.fromarray(rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)).resize(size, 3)
    noise = rng.integers(-25, 26, (size[1], size[0], 1))
    return Image.fromarray((np.asarray(base).astype(int) + noise).clip(0, 255).astype(np.uint8))


def save(im, path, taken="2026:07:04 18:30:00", gps=True, orientation=1):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110], exif[0x0112] = "Apple", "iPhone 15", orientation
    exif.get_ifd(0x8769)[0x9003] = taken
    if gps:
        exif.get_ifd(0x8825).update({1: "N", 2: (40.0, 30.0, 0.0), 3: "W", 4: (74.0, 15.0, 0.0)})
    im.save(path, exif=exif, quality=92)


@pytest.fixture
def folder(tmp_path):
    f = tmp_path / "photos"
    f.mkdir()
    save(picture(1), f / "sharp.jpg")
    save(picture(2), f / "phone.heic", taken="2026:07:05 09:00:00")
    save(picture(3).filter(ImageFilter.GaussianBlur(8)), f / "blurry.jpg", taken="2026:07:06 09:00:00")
    save(picture(1).filter(ImageFilter.GaussianBlur(1)), f / "copy.jpg", taken="2026:07:04 18:30:02")
    picture(4, (590, 1280)).save(f / "IMG_1.PNG")
    (f / "broken.jpg").write_bytes(b"not a photo")
    (f / "clip.mov").write_bytes(b"ignored")
    return f


@pytest.fixture
def con(tmp_path):
    c = connect(tmp_path / "data")
    yield c
    c.close()


def flags(con):
    rows = con.execute("SELECT p.path, f.flag FROM flags f JOIN photos p ON p.id = f.photo_id")
    return {(os.path.basename(p), flag) for p, flag in rows}


def test_scan_reads_metadata_and_flags(con, folder):
    counts = scan(con, folder)
    assert counts["added"] == 5 and counts["failed"] == 1
    assert flags(con) == {("blurry.jpg", "blurry"), ("copy.jpg", "similar"), ("IMG_1.PNG", "screenshot")}
    row = con.execute("SELECT * FROM photos WHERE path LIKE '%phone.heic'").fetchone()
    assert row["taken_at"] == "2026-07-05T09:00:00"
    assert row["camera"] == "Apple iPhone 15"
    assert (row["latitude"], row["longitude"]) == (40.5, -74.25)
    assert con.execute("SELECT COUNT(*) FROM clean_photos").fetchone()[0] == 2
    assert check(con)["photos without a date"] == 1


def test_rotated_photo_has_upright_size(con, folder):
    save(picture(9), folder / "turned.jpg", orientation=6)
    scan(con, folder)
    row = con.execute("SELECT width, height FROM photos WHERE path LIKE '%turned.jpg'").fetchone()
    assert tuple(row) == (600, 800)


def test_second_scan_only_reads_changes(con, folder, monkeypatch):
    scan(con, folder)
    read = []
    original = scan_module.read_photo
    monkeypatch.setattr(scan_module, "read_photo", lambda p: read.append(p.name) or original(p))
    save(picture(5), folder / "new.jpg")
    save(picture(6, (640, 480)), folder / "sharp.jpg")
    (folder / "phone.heic").unlink()
    counts = scan(con, folder)
    assert sorted(read) == ["broken.jpg", "new.jpg", "sharp.jpg"]
    assert (counts["added"], counts["updated"], counts["missing"]) == (1, 1, 1)


def test_decision_survives_rescan_and_beats_flags(con, folder):
    scan(con, folder)
    blurry = con.execute("SELECT id FROM photos WHERE path LIKE '%blurry.jpg'").fetchone()[0]
    con.execute("INSERT INTO decisions (photo_id, choice) VALUES (?, 'keep')", (blurry,))
    scan(con, folder)
    assert blurry in {r["id"] for r in con.execute("SELECT id FROM clean_photos")}


def test_cloud_placeholders_are_never_opened(con, folder, monkeypatch):
    monkeypatch.setattr(scan_module, "is_placeholder", lambda stat: True)
    monkeypatch.setattr(scan_module, "read_photo", lambda p: pytest.fail("opened a placeholder"))
    assert scan(con, folder)["not_downloaded"] == 6


def test_missing_folder_changes_nothing(con, folder, tmp_path):
    scan(con, folder)
    with pytest.raises(NotADirectoryError):
        scan(con, tmp_path / "nope")
    assert con.execute("SELECT COUNT(*) FROM photos WHERE missing = 1").fetchone()[0] == 0


def test_bad_values_are_rejected(con):
    with pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO decisions (photo_id, choice) VALUES (999, 'keep')")


def test_web(con, folder, tmp_path):
    scan(con, folder)
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    for path in ("/", "/api/photos", "/image/1/thumb"):
        assert client.get(path).status_code == 403
        assert client.get(path, params=key).status_code == 200
    photo = client.get("/api/photos", params=key).json()[0]
    put = lambda choice: client.put(f"/api/photos/{photo['id']}/decision", params=key, json={"choice": choice})
    assert put("drop").status_code == 200
    assert client.get("/api/photos", params=key).json()[0]["choice"] == "drop"
    assert put(None).status_code == 200
    assert client.get("/api/photos", params=key).json()[0]["choice"] is None
    assert put("maybe").status_code == 422
