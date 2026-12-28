import os
import sqlite3

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageFilter
from pillow_heif import register_heif_opener

from photodump import __main__ as commands
from photodump import scan as scan_module
from photodump.db import connect
from photodump.model import NAME
from photodump.scan import check, measure_looks, scan
from photodump.style import STYLE, fit_to_vibe, measure_style, read_description, split_grid
from photodump.taste import Taste, fit, load_library, wilson_interval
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


# --- Vibe ---

def grid(gap, color, columns=3, rows=2, size=200):
    sheet = Image.new("RGB", (columns * size + (columns - 1) * gap, rows * size + (rows - 1) * gap), color)
    for i in range(columns * rows):
        sheet.paste(picture(i, (size, size)), (i % columns * (size + gap), i // columns * (size + gap)))
    return sheet


@pytest.mark.parametrize("color", ["white", "black"])
def test_grid_screenshot_is_split(color):
    tiles = split_grid(grid(3, color))
    assert [t.size for t in tiles] == [(200, 200)] * 6


def test_resized_grid_and_leftover_sliver():
    sheet = grid(2, "white", columns=4, rows=3)
    sheet = sheet.crop((0, 185, sheet.width, sheet.height))  # top row nearly scrolled away
    assert len(split_grid(sheet.resize((int(sheet.width * 1.5), int(sheet.height * 1.5))))) == 8


def test_single_photo_is_not_split():
    assert len(split_grid(picture(1))) == 1


def test_description_handles_negation_and_reports_words():
    direction, words = read_description("Muted and warm, nothing bright or saturated, very zorblax")
    assert direction["warmth"] > 0 and direction["vividness"] < 0 and direction["brightness"] < 0
    assert words == ["muted", "warm", "not bright", "not saturated"]
    assert not any(read_description("zorblax")[0].values())


def test_fit_prefers_photos_like_the_references():
    dark, bright = Image.new("RGB", (300, 300), "#3a2618"), Image.new("RGB", (300, 300), "#40a0ff")
    photos = np.array([[measure_style(im)[k] for k in STYLE] for im in (dark, bright)])
    fits = fit_to_vibe(photos, photos[:1], {})
    assert fits[0] > fits[1]
    assert fit_to_vibe(photos, photos[:0], {"warmth": -1.0})[1] > 0


# --- Taste ---

def test_fit_recovers_known_weights():
    rng = np.random.default_rng(0)
    truth, x = np.array([1.5, -1.0, 0.0]), rng.normal(size=(3000, 3))
    won = rng.random(3000) < 1 / (1 + np.exp(-x @ truth))
    x[~won] *= -1  # rows are always winner minus loser
    result = fit(x, np.zeros(3), np.ones(3) * 4)
    assert np.allclose(result.mean, truth, atol=0.2)
    assert (np.abs(result.mean - truth) < 4 * np.sqrt(np.diag(result.cov))).all()


def test_wilson_interval():
    low, high = wilson_interval(15, 20)
    assert (round(low, 3), round(high, 3)) == (0.531, 0.888)  # published example values
    assert wilson_interval(0, 0) == (0.0, 1.0)


class FakeModel:
    """Stands in for the 180 MB image model."""
    def embed(self, images):
        x = np.array([np.asarray(im.resize((16, 16)))[..., :3].reshape(-1) for im in images], dtype=np.float32)
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.fixture
def many(tmp_path, con):
    f = tmp_path / "many"
    f.mkdir()
    for i in range(24):
        tint = Image.new("RGB", (320, 240), "#c06020" if i % 2 else "#2060c0")
        save(Image.blend(picture(i, (320, 240)), tint, 0.5), f / f"{i:02}.jpg", taken=f"2026:01:{i + 1:02} 10:00:00")
    scan(con, f)
    assert measure_looks(con, FakeModel()) == 0
    return f


def test_measuring_fills_gaps_once_and_follows_changes(con, many):
    assert con.execute("SELECT COUNT(*) FROM embeddings WHERE model = ?", (NAME,)).fetchone()[0] == 24
    save(picture(99, (320, 240)), many / "00.jpg")
    scan(con, many)
    assert con.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 23
    measure_looks(con, None)  # no image model: style still works
    assert con.execute("SELECT COUNT(*) FROM style").fetchone()[0] == 24
    assert load_library(con).image.shape[1] == 0


def test_learns_taste_through_the_api(con, many, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    call = lambda method, path, **kw: client.request(method, path, params=key, **kw)
    orange = {r["id"] for r in con.execute("SELECT photo_id AS id FROM features WHERE warmth > 0")}
    a = call("POST", "/api/aesthetics", json={"name": "Orange"}).json()
    assert call("POST", "/api/aesthetics", json={"name": "Orange"}).status_code == 409

    state, first = call("POST", f"/api/aesthetics/{a['id']}/question").json(), None
    for _ in range(40):
        q = state["question"]
        first = first or q
        fits = [p for p in (q["a"], q["b"]) if p in orange]
        state = call("PUT", f"/api/pairs/{q['id']}", json={"winner": fits[0] if len(fits) == 1 else None}).json()
    assert state["answered"] == 40
    assert con.execute("SELECT COUNT(*) FROM pairs WHERE is_test AND answered_at IS NOT NULL").fetchone()[0] == 8

    result = call("GET", f"/api/aesthetics/{a['id']}/ranking").json()
    assert {p["id"] for p in result["photos"][:12]} == orange
    assert result["test"]["right"] == result["test"]["questions"] > 0
    assert call("PUT", f"/api/pairs/{first['id']}", json={"winner": 10 ** 6}).status_code == 422

    last = con.execute("SELECT id FROM pairs WHERE answered_at IS NOT NULL ORDER BY answered_at DESC").fetchone()[0]
    undone = call("POST", f"/api/aesthetics/{a['id']}/undo").json()
    assert undone["answered"] == 39 and undone["question"]["id"] == last


def test_test_answers_never_train_the_model(con, many):
    a = con.execute("INSERT INTO aesthetics (name) VALUES ('x')").lastrowid
    library = load_library(con)
    before = Taste(con, a, library).posterior.mean
    x, y = (int(i) for i in library.ids[:2])
    add = lambda test: con.execute("INSERT INTO pairs (aesthetic_id, photo_a, photo_b, is_test, winner, answered_at) "
                                   "VALUES (?, ?, ?, ?, ?, 'now')", (a, x, y, test, x))
    add(1)
    assert np.array_equal(Taste(con, a, library).posterior.mean, before)
    add(0)
    assert not np.array_equal(Taste(con, a, library).posterior.mean, before)


def test_references_through_the_api(con, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    a = client.post("/api/aesthetics", params=key, json={"name": "A", "description": "warm"}).json()
    file = tmp_path / "grid.png"
    grid(3, "white").save(file)
    added = client.post(f"/api/aesthetics/{a['id']}/references", params=key, content=file.read_bytes()).json()
    assert added["added"] == 6 and len(added["references"]) == 6
    assert client.post(f"/api/aesthetics/{a['id']}/references", params=key, content=b"junk").status_code == 422
    one = added["references"][0]
    assert client.get(f"/reference/{one}", params=key).status_code == 200
    assert client.delete(f"/api/references/{one}", params=key).status_code == 200
    assert client.get(f"/reference/{one}", params=key).status_code == 404


# --- Updating ---

def test_old_data_is_copied_once(folder, tmp_path):
    old = tmp_path / "Downloads" / "stage1" / "photo-dump-picker" / "data"
    con = connect(old)
    scan(con, folder)
    con.execute("INSERT INTO decisions (photo_id, choice) VALUES (1, 'drop')")
    con.commit()  # left open, as if the old window is still running
    (old / "key.txt").write_text("secret")
    new = tmp_path / "home" / "photo-dump-data"
    commands.bring_old_data(new, [tmp_path / "Downloads", tmp_path / "missing"])
    copied = connect(new)
    assert copied.execute("SELECT choice FROM decisions").fetchone()[0] == "drop"
    assert load_key(new) == "secret"
    copied.execute("DELETE FROM decisions")
    copied.commit()
    commands.bring_old_data(new, [tmp_path / "Downloads"])
    assert copied.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 1
    con.close()
    copied.close()
