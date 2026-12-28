import io
import itertools
import os
import sqlite3
import time
from pathlib import Path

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
from photodump.match import LEAST, apply_edits, differences, lowest_good_match, match, suggest
from photodump.post import arrange, choose, kinds
from photodump.profile import EVEN, arrange_grid, grid_cost, share_out
from photodump.taste import Answers, Taste, fit, load_library, wilson_interval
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

def test_fit_recovers_known_weights_and_cutoff():
    rng = np.random.default_rng(0)
    truth, n = np.array([1.5, -1.0, 0.7]), 4000  # the last one is the cutoff
    options = np.zeros((n, 3, 3))
    options[:, :2, :2] = rng.normal(size=(n, 2, 2))
    options[:, 2, 2] = 1
    offered = np.ones((n, 3), dtype=bool)
    offered[: n // 4, 2] = False  # some answers from before "neither" existed
    chosen = np.where(offered, options @ truth + rng.gumbel(size=(n, 3)), -np.inf).argmax(axis=1)
    result = fit(Answers(options, offered, chosen), np.zeros(3), np.ones(3) * 4)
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

    state = call("POST", f"/api/aesthetics/{a['id']}/questions").json()
    first = state["questions"][0]
    assert len(state["questions"]) == 3
    # Pairs where both fit are skipped and teach nothing, so ask enough questions
    # that the other pairs always settle the cutoff.
    for _ in range(80):
        q = state["questions"][0]
        fits = [side for side in "ab" if q[side] in orange]
        choice = fits[0] if len(fits) == 1 else "skip" if fits else "neither"
        state = call("PUT", f"/api/pairs/{q['id']}", json={"choice": choice}).json()
    assert state["answered"] == 80
    assert con.execute("SELECT COUNT(*) FROM pairs WHERE is_test AND answered_at IS NOT NULL").fetchone()[0] == 16

    result = call("GET", f"/api/aesthetics/{a['id']}/ranking").json()
    assert {p["id"] for p in result["photos"] if p["fits"]} == orange
    assert result["test"]["right"] == result["test"]["questions"] > 0
    assert call("PUT", f"/api/pairs/{first['id']}", json={"choice": "c"}).status_code == 422

    last = con.execute("SELECT id FROM pairs WHERE answered_at IS NOT NULL ORDER BY answered_at DESC").fetchone()[0]
    undone = call("POST", f"/api/aesthetics/{a['id']}/undo").json()
    assert undone["answered"] == 79 and undone["questions"][0]["id"] == last

    # The post: only fitting photos, even though more slides were asked for.
    path = f"/api/aesthetics/{a['id']}/single"
    post = call("POST", path, json={"slides": 20}).json()
    assert {s["photo"] for s in post["single"]["slides"]} <= orange and post["proven_best"]
    filled = call("POST", path, json={"slides": 20, "fill": True}).json()
    assert len(filled["single"]["slides"]) > len(post["single"]["slides"])
    post = call("POST", path, json={"slides": 5}).json()["single"]
    photos, one = [s["photo"] for s in post["slides"]], f"/api/posts/{post['id']}"
    assert len(photos) == 5

    # Swap changes one slide in place, and the old photo stays away.
    swapped = call("POST", one + "/swap", json={"photo": photos[2]}).json()
    now = [s["photo"] for s in swapped["single"]["slides"]]
    assert now[2] == swapped["swapped"] != photos[2] and now[:2] + now[3:] == photos[:2] + photos[3:]

    # Reorder, lock one, remove one, then build again around the lock.
    keep = [{"photo": p, "locked": p == now[4]} for p in reversed(now[1:])]
    saved = call("PUT", one, json={"slides": keep}).json()["single"]
    assert [s["photo"] for s in saved["slides"]] == [s["photo"] for s in keep]
    again = {s["photo"]: s["locked"] for s in call("POST", path, json={"slides": 6}).json()["single"]["slides"]}
    assert again[now[4]] and now[0] not in again and photos[2] not in again
    assert call("PUT", one, json={"slides": [{"photo": now[0]}]}).status_code == 409
    assert call("DELETE", path).json()["single"]["slides"] == []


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


# --- Post ---

def random_photos(rng, n):
    x = rng.normal(size=(n, 3))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return rng.random(n), x @ x.T


@pytest.mark.parametrize("seed", range(12))
def test_chosen_set_matches_brute_force(seed):
    fit_chance, alike = random_photos(np.random.default_rng(seed), 9)
    groups, slides, locked = [[0, 1, 2, 3], [4, 5, 6]], 4, seed % 3

    def value(photos):
        if not set(range(locked)) <= set(photos):
            return -np.inf
        if any(sum(i in photos for i in g) > max(2, sum(i < locked for i in g)) for g in groups):
            return -np.inf
        if any(j >= locked and alike[i, j] > 0.9 for i, j in itertools.combinations(photos, 2)):
            return -np.inf
        repeats = [sum(i in photos for i in kind) for kind in kinds(alike)]
        return sum(100 + fit_chance[i] for i in photos) - sum(0.12 * m * (m - 1) / 2 for m in repeats)

    chosen, proven = choose(fit_chance, alike, groups, slides, locked)
    best = max(value(c) for size in range(slides + 1) for c in itertools.combinations(range(9), size))
    assert proven and value(tuple(chosen.tolist())) == pytest.approx(best)


def test_slide_order_is_the_best_one():
    rng = np.random.default_rng(1)
    scores, alike = random_photos(rng, 7)
    style = rng.normal(size=(7, 8))
    order = arrange(scores, alike, style)
    jump = np.linalg.norm(style[:, None] - style[None], axis=2)
    step = alike + 0.5 * jump / jump.mean()
    length = lambda path: sum(step[i, j] for i, j in zip(path, path[1:]))
    first = int(scores.argmax())
    others = itertools.permutations(set(range(7)) - {first})
    assert order[0] == first and sorted(order) == list(range(7))
    assert length(order) == pytest.approx(min(length((first, *rest)) for rest in others), abs=1e-5)


# --- Profile ---

@pytest.mark.parametrize("seed", range(8))
def test_sharing_out_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    fixed, slides, free = [[0], [1, 2]], 3, 6
    alike_groups = [[0, 3, 4], [1, 5], [2, 6, 7, 8]]
    same_moment = [[1, 2, 3, 4], [5, 6, 7]]
    worth = rng.random((free, 2))

    def value(where):  # where[i] is the post of free photo i, or 2 for none
        total = 0
        for p, already in enumerate(fixed):
            new = [i + 3 for i in range(free) if where[i] == p]
            post = already + new
            if len(post) > slides:
                return -np.inf
            for group in same_moment:
                if set(group) & set(new) and len(set(group) & set(post)) > 2:
                    return -np.inf
            total += sum(worth[i - 3, p] for i in new)
            total += sum(100 - EVEN * t for t in range(len(already), len(post)))
            for group in alike_groups:
                count = lambda photos: len(set(group) & set(photos))
                total -= 0.12 * (count(post) * (count(post) - 1) - count(already) * (count(already) - 1)) / 2
        return total

    posts, proven = share_out(worth, fixed, alike_groups, same_moment, slides)
    where = [next((p for p in range(2) if i in posts[p]), 2) for i in range(free)]
    assert proven and value(where) == pytest.approx(max(map(value, itertools.product(range(3), repeat=free))))


@pytest.mark.parametrize("seed", range(5))
def test_grid_order_matches_brute_force(seed):
    step = random_photos(np.random.default_rng(seed), 8)[1]
    order = arrange_grid(step, 6)  # the last two covers are already placed
    best = min(grid_cost(step, [*o, 6, 7]) for o in itertools.permutations(range(6)))
    assert sorted(order) == list(range(6)) and grid_cost(step, order + [6, 7]) == pytest.approx(best)


def test_profile_through_the_api(con, many, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    call = lambda method, path, **kw: client.request(method, path, params=key, **kw)
    a = call("POST", "/api/aesthetics", json={"name": "Warm", "description": "warm"}).json()["id"]
    path = f"/api/aesthetics/{a}/profile"
    photos = lambda state: [[s["photo"] for s in p["slides"]] for p in state["profile"]]
    ids = lambda state: [p["id"] for p in state["profile"]]
    apart = lambda state: len(set(sum(photos(state), []))) == len(sum(photos(state), []))

    call("POST", f"/api/aesthetics/{a}/single", json={"slides": 4})
    state = call("POST", path, json={"posts": 3, "slides": 4}).json()
    assert [len(p) for p in photos(state)] == [4, 4, 4] and apart(state) and state["proven_best"]
    assert len(state["single"]["slides"]) == 4  # the single post is separate

    # More posts go on top, and the first three stay as they were.
    more = call("POST", path + "/more", json={"posts": 2, "slides": 3}).json()
    assert photos(more)[2:] == photos(state) and [len(p) for p in photos(more)[:2]] == [3, 3] and apart(more)

    # Keep one whole post, and one slide of another. Plan the rest again.
    whole, part = more["profile"][3], more["profile"][4]
    call("PUT", f"/api/posts/{whole['id']}", json={"slides": [{"photo": s["photo"], "locked": True} for s in whole["slides"]]})
    one = part["slides"][2]["photo"]
    call("PUT", f"/api/posts/{part['id']}", json={"slides": [{"photo": s["photo"], "locked": s["photo"] == one}
                                                                for s in part["slides"]]})
    again = call("POST", path, json={"posts": 4, "slides": 5}).json()
    now = dict(zip(ids(again), photos(again)))
    assert now[whole["id"]] == [s["photo"] for s in whole["slides"]]
    assert one in now[part["id"]] and len(now[part["id"]]) == 5 and len(now) == 4 and apart(again)

    # Swapping a cover never takes a photo from another post.
    target = part["id"]
    swapped = call("POST", f"/api/posts/{target}/swap", json={"photo": now[target][0]}).json()
    assert apart(swapped) and swapped["swapped"] not in sum(now.values(), [])

    # Reorder and remove.
    order = ids(again)[::-1][:3]
    assert ids(call("PUT", path, json={"posts": order}).json()) == order
    assert call("PUT", path, json={"posts": ids(again)}).status_code == 409
    empty = call("DELETE", path).json()
    assert empty["profile"] == [] and len(empty["single"]["slides"]) == 4

    # Too few photos: equally long posts instead of full and empty ones.
    short = call("POST", path, json={"posts": 6, "slides": 20}).json()
    lengths = [len(p) for p in photos(short)]
    assert max(lengths) - min(lengths) <= 1 and apart(short)


# --- Match ---

def test_match_and_suggested_edits():
    look = lambda im: [measure_style(im)[k] for k in STYLE]
    photo = picture(3, (300, 300)).filter(ImageFilter.GaussianBlur(4))
    muted = apply_edits(photo, {"Saturation": -2, "Brightness": -2})
    references = np.array([look(muted)] * 3)
    assert match(references, references)[0] == pytest.approx(1)
    result = suggest(photo, references)
    steps = {e["name"]: e["steps"] for e in result["edits"]}
    assert steps["Saturation"] < 0 and steps["Brightness"] < 0
    assert result["match"] < result["after"]
    assert suggest(muted, references)["edits"] == []

    # The editor shows the best edits even if you already made them yourself.
    done = suggest(photo, references, steps)
    assert done["edits"] == [] and done["ideal"] == result["ideal"] == {"steps": steps, "match": result["after"]}


def test_reasons_name_what_is_different():
    rng = np.random.default_rng(0)
    references = 0.4 + rng.normal(size=(10, 8)) * LEAST / 4
    centre = references.mean(axis=0)
    assert differences(centre, references) == ""
    assert differences(centre, references, at_least=1).endswith("than your examples")
    change = lambda **by: centre + np.array([by.get(name, 0) for name in STYLE])
    assert differences(change(brightness=0.4), references) == "is brighter than your examples"
    # Bright area says the same as brightness, so it is not repeated.
    both = differences(change(brightness=0.4, light=0.3, clutter=0.5), references)
    assert both in ("is brighter and busier than your examples", "is busier and brighter than your examples")
    assert differences(change(warmth=-0.3, dark=0.5), references) == \
        "is cooler, and has more deep shadow, than your examples"
    bar = lowest_good_match(references)
    far = change(brightness=0.4, clutter=0.5, warmth=0.3)
    assert match(centre[None], references)[0] > bar > match(far[None], references)[0]


def test_photos_from_the_phone(con, many, tmp_path):
    data = tmp_path / "data"
    client, key = TestClient(create_app(data)), {"key": load_key(data)}
    call = lambda method, path, **kw: client.request(method, path, params={**key, **kw.pop("params", {})}, **kw)

    def send(file, name="image.jpg"):
        return call("POST", "/api/photos", params={"name": name}, content=file.read_bytes())

    def finished():
        for _ in range(200):
            state = call("GET", "/api/uploads").json()
            if not state["working"]:
                assert state["problem"] is None
                return {p["added"]: p for p in call("GET", "/api/photos").json() if p["added"]}
            time.sleep(0.05)
        pytest.fail("never finished")

    save(picture(50), tmp_path / "a.jpg", taken="2026:08:01 10:00:00")
    save(picture(51), tmp_path / "b.heic", taken="2026:08:02 10:00:00")
    save(picture(52).filter(ImageFilter.GaussianBlur(8)), tmp_path / "blurry.jpg", taken="2026:08:03 10:00:00")
    names = [send(tmp_path / "a.jpg").json()["file"], send(tmp_path / "b.heic").json()["file"],
             send(tmp_path / "blurry.jpg", "../../evil/../x y.jpg").json()["file"]]
    assert send(tmp_path / "a.jpg").json()["file"] == names[0]  # sent twice, saved once
    assert names[1].endswith(".heic") and names[2].startswith("x_y-")
    (tmp_path / "c.txt").write_bytes(b"not a photo")
    assert send(tmp_path / "c.txt").status_code == 422
    cut = tmp_path / "cut.jpg"
    cut.write_bytes((tmp_path / "a.jpg").read_bytes()[:20000])
    assert send(cut).status_code == 422
    added = finished()
    assert set(added) == set(names) == {f.name for f in (data / "added photos").iterdir()}
    assert added[names[2]]["flags"] == ["blurry"] and added[names[0]]["flags"] == []
    assert con.execute("SELECT COUNT(*) FROM style").fetchone()[0] == 27
    assert (data / "added photos") in commands.known_folders(con)

    # Your own photos go at the end of a post, and stay when it is built again.
    a = call("POST", "/api/aesthetics", json={"name": "Warm", "description": "warm"}).json()["id"]
    post = call("POST", f"/api/aesthetics/{a}/single", json={"slides": 4}).json()["single"]
    mine = [added[names[2]]["id"], added[names[0]]["id"]]
    now = call("POST", f"/api/posts/{post['id']}/photos", json={"photos": mine + [post["slides"][0]["photo"]]}).json()
    assert now["added"] == 2 and [s["photo"] for s in now["single"]["slides"]][-2:] == mine
    again = call("POST", f"/api/aesthetics/{a}/single", json={"slides": 6}).json()["single"]["slides"]
    assert set(mine) <= {s["photo"] for s in again if s["locked"]}


def test_slides_that_do_not_match_say_why(con, many, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    a = client.post("/api/aesthetics", params=key, json={"name": "Orange"}).json()["id"]
    for i in range(1, 12, 2):  # the orange ones
        client.post(f"/api/aesthetics/{a}/references", params=key, content=(many / f"{i:02}.jpg").read_bytes())
    Image.new("RGB", (320, 240), "#0000ff").save(many / "plain.jpg")
    scan(con, many)
    measure_looks(con, FakeModel())
    ids = {Path(r["path"]).name: r["id"] for r in con.execute("SELECT id, path FROM photos")}
    post = client.get(f"/api/aesthetics/{a}/posts", params=key).json()["single"]["id"]
    state = client.post(f"/api/posts/{post}/photos", params=key, json={"photos": [ids["13.jpg"], ids["plain.jpg"]]}).json()
    orange, blue = [s["why_off"] for s in state["single"]["slides"]]
    assert orange == "" and "cooler" in blue
    assert client.get(f"/api/aesthetics/{a}/photos/{ids['plain.jpg']}/match", params=key).json()["why_off"] == blue


def test_match_through_the_api(con, many, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    a = client.post("/api/aesthetics", params=key, json={"name": "A"}).json()["id"]
    assert client.get(f"/api/aesthetics/{a}/photos/1/match", params=key).status_code == 409
    client.post(f"/api/aesthetics/{a}/references", params=key, content=(many / "01.jpg").read_bytes())
    assert client.get(f"/api/aesthetics/{a}/photos/2/match", params=key).json()["match"] > 0.9
    ranking = client.get(f"/api/aesthetics/{a}/ranking", params=key).json()
    assert 0 < ranking["match"] < 1 and ranking["examples_match"] is None


def test_iphone_shortcut_sends_only_new_photos(con, many, tmp_path):
    data = tmp_path / "data"
    client, key = TestClient(create_app(data)), {"key": load_key(data)}
    shot = picture(70, (1200, 900))
    save(shot, many / "cable.heic", taken="2026:09:01 10:00:00")
    scan(con, many)
    address = client.get("/api/iphone", params=key).json()["path"]
    send = lambda file: client.post(address, content=file.read_bytes()).json()["photo"]

    save(shot, tmp_path / "same.jpg", taken="2026:09:01 10:00:00")  # as converted by the phone
    save(picture(71, (1200, 900)), tmp_path / "burst.jpg", taken="2026:09:01 10:00:00")
    (tmp_path / "video.mov").write_bytes(b"not a photo")
    assert [send(tmp_path / n) for n in ("same.jpg", "burst.jpg", "video.mov")] == ["known", "new", "failed"]
    assert [send(tmp_path / n) for n in ("same.jpg", "burst.jpg")] == ["known", "known"]
    run = client.get("/api/uploads", params=key).json()["iphone"]
    assert (run["new"], run["known"], run["failed"]) == (1, 3, 1) and run["ago"] < 60
    assert len(list((data / "added photos").iterdir())) == 1

    # The Shortcut's address can add photos and nothing else.
    only_send = address.split("key=")[1]
    assert client.get("/api/photos", params={"key": only_send}).status_code == 403
    assert client.post("/api/photos", params={"key": only_send}).status_code == 403
    assert client.post("/iphone", params={"key": "guess"}, content=b"x").status_code == 403
    for _ in range(200):
        if not client.get("/api/uploads", params=key).json()["working"]:
            break
        time.sleep(0.05)


def test_edits_change_the_photo_but_never_the_file(con, many, tmp_path):
    client, key = TestClient(create_app(tmp_path / "data")), {"key": load_key(tmp_path / "data")}
    call = lambda method, path, **kw: client.request(method, path, params={**key, **kw.pop("params", {})}, **kw)
    big = picture(60, (4032, 3024))
    save(big, many / "big.jpg", taken="2026:03:01 10:00:00", orientation=6)
    scan(con, many)
    measure_looks(con, FakeModel())
    photo = con.execute("SELECT id FROM photos WHERE path LIKE '%big.jpg'").fetchone()[0]
    call("PUT", f"/api/photos/{photo}/decision", json={"choice": "keep"})
    before = (many / "big.jpg").read_bytes()
    a = call("POST", "/api/aesthetics", json={"name": "Dark"}).json()["id"]
    dark = tmp_path / "dark.jpg"
    apply_edits(big.resize((800, 600)).rotate(-90, expand=True), {"Brightness": -3, "Saturation": -3}).save(dark)
    call("POST", f"/api/aesthetics/{a}/references", content=dark.read_bytes())
    look = lambda: call("GET", f"/api/aesthetics/{a}/photos/{photo}/match").json()
    show = lambda **kw: call("GET", f"/image/{photo}/medium", params=kw).content
    first, original = look(), show()
    version = next(p["version"] for p in call("GET", "/api/photos").json() if p["id"] == photo)

    edits = {"Brightness": -3, "Saturation": -3}
    tried = call("POST", f"/api/aesthetics/{a}/photos/{photo}/try", json={"edits": edits}).json()
    assert show() == original  # trying saves nothing
    assert first["why_off"] and tried["why_off"] == ""  # and says whether it matches now
    tried = tried["match"]
    saved = call("PUT", f"/api/photos/{photo}/edits", json={"edits": edits}).json()
    assert saved["edits"] == edits and saved["version"] != version
    listed = next(p for p in call("GET", "/api/photos").json() if p["id"] == photo)
    assert (listed["version"], listed["edits"]) == (saved["version"], edits)
    assert look()["match"] == pytest.approx(tried, abs=0.02) and tried > first["match"] + 0.1
    assert look()["edits"] == []  # already better than any suggestion
    ranked = {p["id"]: p["match"] for p in call("GET", f"/api/aesthetics/{a}/ranking").json()["photos"]}
    assert ranked[photo] == pytest.approx(tried, abs=0.02)
    assert show() != original and show(original=True) == original

    full = call("GET", f"/full/{photo}")
    with Image.open(io.BytesIO(full.content)) as im:
        assert im.size == (3024, 4032) and im.getexif().get(0x0112, 1) == 1
        assert im.getexif().get_ifd(0x8769)[0x9003] == "2026:03:01 10:00:00"
        upright = big.rotate(-90, expand=True)
        wanted = np.asarray(apply_edits(upright, edits), dtype=int)
        assert np.abs(np.asarray(im.convert("RGB"), dtype=int) - wanted).mean() < 4
    assert (many / "big.jpg").read_bytes() == before

    assert call("PUT", f"/api/photos/{photo}/edits", json={"edits": {"Brightness": 99}}).status_code == 422
    assert call("PUT", f"/api/photos/{photo}/edits", json={"edits": {"Blur": 1}}).status_code == 422
    assert call("PUT", f"/api/photos/{photo}/edits", json={"edits": {"Brightness": 0}}).json() == {"edits": {}, "version": version}
    assert show() == original and look()["match"] == first["match"]


# --- Updating ---

def test_stage_2_database_keeps_its_answers(tmp_path):
    con = connect(tmp_path)
    con.executescript("""
        DROP TABLE pairs;
        CREATE TABLE pairs (id INTEGER PRIMARY KEY, aesthetic_id INTEGER NOT NULL, photo_a INTEGER NOT NULL,
            photo_b INTEGER NOT NULL, is_test INTEGER NOT NULL, winner INTEGER, answered_at TEXT);
        INSERT INTO aesthetics (id, name) VALUES (1, 'x');
        INSERT INTO pairs VALUES (1, 1, 5, 6, 0, 5, 'then'), (2, 1, 7, 8, 0, NULL, 'then');""")
    con.close()
    con = connect(tmp_path)
    assert [tuple(r) for r in con.execute("SELECT winner, neither, offered_neither FROM pairs")] == [(5, 0, 0), (None, 0, 0)]
    con.close()
    client, key = TestClient(create_app(tmp_path)), {"key": load_key(tmp_path)}
    assert client.post("/api/aesthetics/1/questions", params=key).json()["old_skips"] == 1
    assert client.post("/api/aesthetics/1/old-skips-fit-neither", params=key).json()["old_skips"] == 0
    assert connect(tmp_path).execute("SELECT neither FROM pairs WHERE id = 2").fetchone()[0] == 1


def test_stage_3_post_moves_to_the_new_tables(con, many, tmp_path):
    con.executescript("""
        INSERT INTO aesthetics (id, name) VALUES (1, 'x');
        CREATE TABLE slides (aesthetic_id INTEGER, position INTEGER, photo_id INTEGER, locked INTEGER);
        INSERT INTO slides VALUES (1, 0, 3, 1), (1, 1, 2, 0);""")
    for _ in range(2):
        again = connect(tmp_path / "data")
        rows = again.execute("SELECT photo_id, s.locked FROM post_slides s JOIN posts p ON p.id = post_id "
                             "WHERE aesthetic_id = 1 AND p.position IS NULL ORDER BY s.position").fetchall()
        assert [tuple(r) for r in rows] == [(3, 1), (2, 0)]
        again.close()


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
