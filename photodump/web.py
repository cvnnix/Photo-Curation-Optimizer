"""The phone page and the small API behind it."""
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from . import update
from .db import connect
from .edits import LIMIT, edits_of, full_size, save_edits
from .features import open_small
from .match import apply_edits, examples_match, match, suggest, why_no_match
from .post import build
from .profile import Draft, lookalikes, plan
from .style import STYLE, measure_style, read_description, split_grid
from .taste import TEST_EVERY, Taste, load_library
from .uploads import Uploads

STATIC = Path(__file__).parent / "static"
SIZES = {"large": 1600, "medium": 900, "thumb": 400}
MAX_POSTS = 24
MAX_SLIDES = 20
AHEAD = 3              # questions sent at once, so the next one is already on the phone
MAX_UPLOAD = 40 * 2 ** 20


class Decision(BaseModel):
    choice: Literal["keep", "drop"] | None  # None clears the decision


class AestheticIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    description: str = Field("", max_length=1000)


class Answer(BaseModel):
    choice: Literal["a", "b", "neither", "skip"]


class PostSize(BaseModel):
    slides: int = Field(ge=1, le=MAX_SLIDES)
    fill: bool = False  # allow photos that don't quite fit


class ProfileSize(PostSize):
    posts: int = Field(ge=1, le=MAX_POSTS)


class PostOrder(BaseModel):
    posts: list[int] = Field(max_length=MAX_POSTS)


class Swap(BaseModel):
    photo: int


class Edits(BaseModel):
    """Slider values. Left out means 0."""
    edits: dict[Literal["Brightness", "Contrast", "Saturation", "Warmth"],
                Annotated[float, Field(ge=-LIMIT, le=LIMIT, allow_inf_nan=False)]]


class Photos(BaseModel):
    photos: list[int] = Field(max_length=MAX_SLIDES)


class Slide(BaseModel):
    photo: int
    locked: bool = False


class Slides(BaseModel):
    slides: list[Slide] = Field(max_length=MAX_SLIDES)


def load_key(data_dir: Path) -> str:
    """The secret in the page's link. Without it, nobody on the Wi-Fi gets in."""
    data_dir.mkdir(parents=True, exist_ok=True)
    file = data_dir / "key.txt"
    if not file.exists():
        file.write_text(secrets.token_urlsafe(16))
    return file.read_text().strip()


def create_app(data_dir: Path, restart=None) -> FastAPI:
    """`restart` stops the app so the launcher can start a new version."""
    key = load_key(data_dir)
    # The iPhone Shortcut gets its own key, which can add photos but not see any.
    send_key = hmac.new(key.encode(), b"iphone", "sha256").hexdigest()[:24]
    updating, running = threading.Lock(), update.version()
    uploads = Uploads(data_dir)
    suggested = {}  # suggestions already worked out

    def require_key(request: Request):
        given = request.query_params.get("key", "")
        wanted = send_key if request.url.path == "/iphone" else key
        if not secrets.compare_digest(given.encode(), wanted.encode()):
            raise HTTPException(403, "Open the full link shown on your PC.")

    app = FastAPI(dependencies=[Depends(require_key)], docs_url=None, redoc_url=None,
                  openapi_url=None)

    def open_db():
        con = connect(data_dir)
        try:
            yield con
        finally:
            con.close()

    db = Depends(open_db, scope="function")

    # --- The page ---

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Referrer-Policy": "no-referrer",
                                                            "Cache-Control": "no-cache"})

    @app.get("/jost.woff2")
    def font():
        return FileResponse(STATIC / "jost.woff2", media_type="font/woff2",
                            headers={"Cache-Control": "private, max-age=31536000"})

    @app.get("/icon.png")
    def icon():
        im = Image.new("RGB", (180, 180), "#33251c")
        for x, color in ((34, "#7a5f4b"), (61, "#b2947a"), (88, "#f4f0ea")):
            im.paste(color, (x, 53, x + 58, 53 + 74))
        out = BytesIO()
        im.save(out, "PNG")
        return Response(out.getvalue(), media_type="image/png")

    # --- Updates ---

    @app.get("/api/version")
    def app_version():
        return {"version": running, "result": update.last_result()}

    @app.post("/api/update")
    def update_app():
        """Download the newest version, then restart into it."""
        if not restart or not running:
            raise HTTPException(409, "Updates only work when you start the app with Start photo dump.bat.")
        if not updating.acquire(blocking=False):
            raise HTTPException(409, "An update is already under way.")
        try:
            newest = update.latest()
            if newest["version"] == running:
                updating.release()
                return {"restarting": False}
            update.fetch(newest["version"])
        except Exception as error:
            updating.release()
            if isinstance(error, update.UpdateError):
                raise HTTPException(502, str(error))
            raise
        restart()  # `updating` stays held, so a second tap does nothing
        return {"restarting": True, **newest}

    # --- Photos ---

    @app.get("/api/photos")
    def photos(con=db):
        rows = con.execute("""
            SELECT p.id, p.path, p.taken_at, p.mtime_ns AS version, d.choice, e.sliders,
                   GROUP_CONCAT(f.flag) AS flags, MAX(f.similar_to) AS similar_to
            FROM photos p
            LEFT JOIN flags f ON f.photo_id = p.id
            LEFT JOIN decisions d ON d.photo_id = p.id
            LEFT JOIN edits e ON e.photo_id = p.id
            WHERE p.missing = 0
            GROUP BY p.id
            ORDER BY p.taken_at IS NULL, p.taken_at DESC, p.id DESC""")
        folder = uploads.folder.resolve()

        def show(r):
            path = Path(r["path"])
            return {**{k: r[k] for k in ("id", "taken_at", "choice", "similar_to")}, "version": f"{r['version']}{edit_mark(r['sliders'])}",
                    "edits": json.loads(r["sliders"] or "{}"),
                    "flags": r["flags"].split(",") if r["flags"] else [],
                    "added": path.name if path.parent == folder else None}  # sent from the phone
        return [show(r) for r in rows]

    async def upload(request: Request) -> bytes:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "That image is too big.")
        return bytes(data)

    @app.post("/api/photos")
    def add_photo(name: str = "", data: bytes = Depends(upload)):
        """Save a photo sent from the phone and start checking it."""
        try:
            return {"file": uploads.add(data, name)}
        except Exception:
            raise HTTPException(422, "That file could not be read as a photo.")

    @app.get("/api/uploads")
    def upload_progress():
        run = uploads.run
        return {"working": uploads.working, "problem": uploads.problem,
                "iphone": {**run, "ago": time.time() - run["at"]}}

    @app.get("/api/iphone")
    def iphone_address():
        return {"path": f"/iphone?key={send_key}"}

    @app.post("/iphone")
    async def from_iphone(request: Request):
        """One photo from the Shortcut. Always answers normally: an error would stop the rest."""
        data, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size <= MAX_UPLOAD:
                data.append(chunk)
        photo = b"".join(data) if size <= MAX_UPLOAD else b""
        return {"photo": await run_in_threadpool(uploads.receive, photo)}

    @app.put("/api/photos/{photo_id}/decision")
    def decide(photo_id: int, body: Decision, con=db):
        if not con.execute("SELECT 1 FROM photos WHERE id = ?", (photo_id,)).fetchone():
            raise HTTPException(404)
        if body.choice is None:
            con.execute("DELETE FROM decisions WHERE photo_id = ?", (photo_id,))
        else:
            con.execute("INSERT OR REPLACE INTO decisions (photo_id, choice) VALUES (?, ?)",
                        (photo_id, body.choice))
        con.commit()
        return {"ok": True}

    @app.get("/image/{photo_id}/{size}")
    def image(photo_id: int, size: Literal["thumb", "medium", "large"], original: bool = False, con=db):
        row = con.execute("SELECT path, mtime_ns FROM photos WHERE id = ? AND missing = 0",
                          (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        cached = preview_file(data_dir, photo_id, row["mtime_ns"], size)
        try:
            if not cached.exists():
                make_previews(data_dir, photo_id, row["path"], row["mtime_ns"])
            if not original and (edits := edits_of(con, photo_id)):
                cached = edited_preview(cached, edits)
        except OSError:
            raise HTTPException(404, "The original file could not be read.")
        return FileResponse(cached, headers={"Cache-Control": "private, max-age=604800"})

    # --- Edits ---

    def photo_row(con, photo_id: int):
        row = con.execute("SELECT * FROM photos WHERE id = ? AND missing = 0", (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        return row

    @app.put("/api/photos/{photo_id}/edits")
    def edit_photo(photo_id: int, body: Edits, con=db):
        """Save edits, or go back to the original with none."""
        row = photo_row(con, photo_id)
        try:
            copy = preview_file(data_dir, photo_id, row["mtime_ns"], "medium")
            if not copy.exists():
                make_previews(data_dir, photo_id, row["path"], row["mtime_ns"])
            save_edits(con, photo_id, body.edits, copy)
        except OSError:
            raise HTTPException(404, "The original file could not be read.")
        con.commit()
        edits = edits_of(con, photo_id)
        return {"edits": edits, "version": f"{row['mtime_ns']}{edit_mark(json.dumps(edits) if edits else None)}"}

    @app.get("/full/{photo_id}")
    def full(photo_id: int, con=db):
        """The photo with your edits at full size, for saving."""
        row = photo_row(con, photo_id)
        try:
            data = full_size(Path(row["path"]), edits_of(con, photo_id))
        except OSError:
            raise HTTPException(404, "The original file could not be read.")
        name = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(row["path"]).stem) or "photo"
        return Response(data, media_type="image/jpeg", headers={
            "Content-Disposition": f'inline; filename="{name}-edited.jpg"', "Cache-Control": "no-store"})

    # --- Aesthetics and their references ---

    def find(con, aesthetic_id: int):
        row = con.execute("SELECT * FROM aesthetics WHERE id = ?", (aesthetic_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        return row

    def describe(con, row) -> dict:
        one = lambda sql: con.execute(sql, (row["id"],)).fetchone()[0]
        return {
            "id": row["id"], "name": row["name"], "description": row["description"],
            "understood": read_description(row["description"])[1],
            "references": [r["id"] for r in con.execute(
                "SELECT id FROM reference_images WHERE aesthetic_id = ? ORDER BY id", (row["id"],))],
            "answered": one("SELECT COUNT(*) FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL"),
        }

    def name_taken(con, name: str, other_than: int = 0) -> bool:
        return con.execute("SELECT 1 FROM aesthetics WHERE name = ? AND id <> ?",
                           (name, other_than)).fetchone() is not None

    @app.get("/api/aesthetics")
    def aesthetics(con=db):
        return [describe(con, r) for r in con.execute("SELECT * FROM aesthetics ORDER BY id").fetchall()]

    @app.post("/api/aesthetics")
    def add_aesthetic(body: AestheticIn, con=db):
        if name_taken(con, body.name):
            raise HTTPException(409, "You already have an aesthetic with that name.")
        new = con.execute("INSERT INTO aesthetics (name, description) VALUES (?, ?)",
                          (body.name, body.description)).lastrowid
        con.commit()
        return describe(con, find(con, new))

    @app.put("/api/aesthetics/{aesthetic_id}")
    def change_aesthetic(aesthetic_id: int, body: AestheticIn, con=db):
        find(con, aesthetic_id)
        if name_taken(con, body.name, aesthetic_id):
            raise HTTPException(409, "You already have an aesthetic with that name.")
        con.execute("UPDATE aesthetics SET name = ?, description = ? WHERE id = ?",
                    (body.name, body.description, aesthetic_id))
        con.commit()
        return describe(con, find(con, aesthetic_id))

    @app.post("/api/aesthetics/{aesthetic_id}/references")
    def add_references(aesthetic_id: int, data: bytes = Depends(upload), con=db):
        find(con, aesthetic_id)
        try:
            tiles = split_grid(open_small(BytesIO(data), 2400))
        except Exception:
            raise HTTPException(422, "That file could not be read as an image.")
        folder = data_dir / "references"
        folder.mkdir(exist_ok=True)
        for tile in tiles:
            tile.thumbnail((800, 800))
            name = f"{secrets.token_hex(8)}.jpg"
            tile.save(folder / name, "JPEG", quality=90)
            con.execute("INSERT INTO reference_images (aesthetic_id, file, style) VALUES (?, ?, ?)",
                        (aesthetic_id, name, json.dumps(measure_style(tile))))
        con.commit()
        return {**describe(con, find(con, aesthetic_id)), "added": len(tiles)}

    @app.delete("/api/references/{reference_id}")
    def remove_reference(reference_id: int, con=db):
        row = con.execute("DELETE FROM reference_images WHERE id = ? RETURNING file",
                          (reference_id,)).fetchall()
        if not row:
            raise HTTPException(404)
        con.commit()
        (data_dir / "references" / row[0]["file"]).unlink(missing_ok=True)
        return {"ok": True}

    @app.get("/reference/{reference_id}")
    def reference_image(reference_id: int, con=db):
        row = con.execute("SELECT file FROM reference_images WHERE id = ?", (reference_id,)).fetchone()
        file = data_dir / "references" / row["file"] if row else None
        if not file or not file.exists():
            raise HTTPException(404)
        return FileResponse(file, headers={"Cache-Control": "private, max-age=604800"})

    # --- Questions and results ---

    def questions(con, aesthetic_id: int) -> dict:
        """The open questions, topped up to AHEAD of them."""
        find(con, aesthetic_id)
        library = load_library(con)
        here = library.index()
        one = lambda sql: con.execute(sql, (aesthetic_id,)).fetchone()[0]
        answered = one("SELECT COUNT(*) FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL")
        waiting = []
        for q in con.execute("SELECT * FROM pairs WHERE aesthetic_id = ? AND answered_at IS NULL "
                             "ORDER BY id", (aesthetic_id,)).fetchall():
            if q["photo_a"] in here and q["photo_b"] in here:
                waiting.append(q)
            else:  # you left out one of its photos since
                con.execute("DELETE FROM pairs WHERE id = ?", (q["id"],))
        if len(waiting) < AHEAD:
            asked = {frozenset((r["photo_a"], r["photo_b"])) for r in con.execute(
                "SELECT photo_a, photo_b FROM pairs WHERE aesthetic_id = ?", (aesthetic_id,))}
            taste, rng = Taste(con, aesthetic_id, library), np.random.default_rng()
            while len(waiting) < AHEAD:
                is_test = (answered + len(waiting)) % TEST_EVERY == TEST_EVERY - 1
                # Avoid showing a waiting photo again straight away.
                shown = {p for q in waiting for p in (q["photo_a"], q["photo_b"])}
                pair = taste.next_pair(asked, is_test, rng, shown) or taste.next_pair(asked, is_test, rng)
                if not pair:
                    break
                asked.add(frozenset(pair))
                new = con.execute("INSERT INTO pairs (aesthetic_id, photo_a, photo_b, is_test) "
                                  "VALUES (?, ?, ?, ?)", (aesthetic_id, *pair, int(is_test))).lastrowid
                waiting.append(con.execute("SELECT * FROM pairs WHERE id = ?", (new,)).fetchone())
        con.commit()
        return {"answered": answered, "photos": len(library.ids),
                "questions": [{"id": q["id"], "a": q["photo_a"], "b": q["photo_b"]} for q in waiting],
                "old_skips": one("SELECT COUNT(*) FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL "
                                 "AND winner IS NULL AND neither = 0 AND offered_neither = 0")}

    @app.post("/api/aesthetics/{aesthetic_id}/questions")
    def open_questions(aesthetic_id: int, con=db):
        return questions(con, aesthetic_id)

    @app.put("/api/pairs/{pair_id}")
    def answer(pair_id: int, body: Answer, con=db):
        row = con.execute("SELECT * FROM pairs WHERE id = ?", (pair_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        winner = {"a": row["photo_a"], "b": row["photo_b"]}.get(body.choice)
        con.execute("UPDATE pairs SET winner = ?, neither = ?, offered_neither = 1, "
                    "answered_at = strftime('%Y-%m-%d %H:%M:%f', 'now') WHERE id = ?",
                    (winner, int(body.choice == "neither"), pair_id))
        con.commit()
        return questions(con, row["aesthetic_id"])

    @app.post("/api/aesthetics/{aesthetic_id}/undo")
    def undo(aesthetic_id: int, con=db):
        con.execute("""UPDATE pairs SET winner = NULL, neither = 0, offered_neither = 0, answered_at = NULL
            WHERE id = (SELECT id FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL
                        ORDER BY answered_at DESC, id DESC LIMIT 1)""", (aesthetic_id,))
        con.commit()
        return questions(con, aesthetic_id)

    @app.post("/api/aesthetics/{aesthetic_id}/old-skips-fit-neither")
    def old_skips_fit_neither(aesthetic_id: int, con=db):
        """Before "neither" existed, "can't decide" was the only way to say it."""
        con.execute("UPDATE pairs SET neither = 1, offered_neither = 1 WHERE aesthetic_id = ? "
                    "AND answered_at IS NOT NULL AND winner IS NULL AND offered_neither = 0", (aesthetic_id,))
        con.commit()
        return questions(con, aesthetic_id)

    # --- Vibe match ---

    def reference_styles(con, aesthetic_id: int) -> np.ndarray:
        rows = [json.loads(r["style"]) for r in con.execute(
            "SELECT style FROM reference_images WHERE aesthetic_id = ?", (aesthetic_id,))]
        return np.array([[r[k] for k in STYLE] for r in rows]).reshape(-1, len(STYLE))

    def matches(con, aesthetic_id: int, library) -> dict[int, float]:
        references = reference_styles(con, aesthetic_id)
        if not len(references) or not len(library.ids):
            return {}
        return dict(zip(library.ids.tolist(), match(library.style, references).tolist()))

    def small_photo(con, photo_id: int, size: str) -> Image.Image:
        row = con.execute("SELECT path, mtime_ns FROM photos WHERE id = ? AND missing = 0",
                          (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        file = preview_file(data_dir, photo_id, row["mtime_ns"], size)
        try:
            if not file.exists():
                make_previews(data_dir, photo_id, row["path"], row["mtime_ns"])
            return open_small(file, SIZES[size])
        except OSError:
            raise HTTPException(404, "The original file could not be read.")

    def why_off(con, aesthetic_id: int, taste: Taste):
        """A function that says why a photo doesn't match, or gives "" if it does."""
        references, where = reference_styles(con, aesthetic_id), taste.library.index()
        scores, cutoff = taste.scores(), taste.posterior.mean[-1]

        def why(photo_id: int) -> str:
            row = where.get(photo_id)
            if row is None:
                return ""
            style = taste.library.style[row]
            if len(references) and (reason := why_no_match(style, references)):
                return reason
            if taste.knows_cutoff and scores[row] <= cutoff:
                return "is unlike the photos you picked in Choose"
            return ""
        return why

    def suggestions(con, aesthetic_id: int, photo_id: int) -> dict:
        find(con, aesthetic_id)
        references = reference_styles(con, aesthetic_id)
        if not len(references):
            raise HTTPException(409, "Add example images on the Vibe page to see how well photos match.")
        row, edits = photo_row(con, photo_id), edits_of(con, photo_id)
        key = (photo_id, row["mtime_ns"], json.dumps(edits), references.tobytes())
        if key not in suggested:  # trying the edits takes a third of a second
            if len(suggested) > 2000:
                suggested.clear()
            suggested[key] = suggest(small_photo(con, photo_id, "thumb"), references, edits)
        return suggested[key]

    @app.get("/api/aesthetics/{aesthetic_id}/photos/{photo_id}/match")
    def photo_match(aesthetic_id: int, photo_id: int, con=db):
        found = suggestions(con, aesthetic_id, photo_id)
        return {**found, "why_off": why_off(con, aesthetic_id, Taste(con, aesthetic_id, load_library(con)))(photo_id)}

    @app.post("/api/aesthetics/{aesthetic_id}/photos/{photo_id}/try")
    def try_edits(aesthetic_id: int, photo_id: int, body: Edits, con=db):
        """The match with these edits and what is still off, without saving them."""
        find(con, aesthetic_id)
        references = reference_styles(con, aesthetic_id)
        if not len(references):
            return {"match": None, "why_off": ""}
        style = measure_style(apply_edits(small_photo(con, photo_id, "thumb"), body.edits))
        row = np.array([style[name] for name in STYLE])
        return {"match": float(match(row[None], references)[0]), "why_off": why_no_match(row, references)}

    # --- Posts ---

    def single(con, aesthetic_id: int) -> int:
        """The id of the post that stands alone, outside the profile."""
        con.execute("INSERT OR IGNORE INTO posts (aesthetic_id) VALUES (?)", (aesthetic_id,))
        return con.execute("SELECT id FROM posts WHERE aesthetic_id = ? AND position IS NULL",
                           (aesthetic_id,)).fetchone()["id"]

    def profile(con, aesthetic_id: int) -> list[int]:
        return [r["id"] for r in con.execute("SELECT id FROM posts WHERE aesthetic_id = ? AND position "
                                             "IS NOT NULL ORDER BY position", (aesthetic_id,))]

    def slides_of(con, post_id: int) -> list[tuple[int, bool]]:
        return [(r["photo_id"], bool(r["locked"])) for r in con.execute(
            "SELECT s.* FROM post_slides s JOIN photos p ON p.id = s.photo_id "
            "WHERE post_id = ? AND p.missing = 0 ORDER BY position", (post_id,))]

    def save_slides(con, post_id: int, slides: list[tuple[int, bool]]) -> None:
        con.execute("DELETE FROM post_slides WHERE post_id = ?", (post_id,))
        con.executemany("INSERT INTO post_slides VALUES (?, ?, ?, ?)",
                        [(post_id, n, photo, int(lock)) for n, (photo, lock) in enumerate(slides)])

    def save_profile(con, aesthetic_id: int, posts: list[int]) -> None:
        """Keep these posts, in this order, and delete the others."""
        for old in set(profile(con, aesthetic_id)) - set(posts):
            con.execute("DELETE FROM posts WHERE id = ?", (old,))
        con.executemany("UPDATE posts SET position = ? WHERE id = ?", [(n, p) for n, p in enumerate(posts)])

    def save_drafts(con, aesthetic_id: int, drafts: list[Draft], locked: set[int]) -> list[int]:
        for d in drafts:
            if d.id is None:
                d.id = con.execute("INSERT INTO posts (aesthetic_id, position) VALUES (?, 0)",
                                   (aesthetic_id,)).lastrowid
            save_slides(con, d.id, [(p, p in locked) for p in d.photos])
        return [d.id for d in drafts]

    def reject(con, aesthetic_id: int, photos) -> None:
        con.executemany("INSERT OR IGNORE INTO rejected VALUES (?, ?)", [(aesthetic_id, p) for p in photos])

    def rejected(con, aesthetic_id: int) -> set[int]:
        return {r["photo_id"] for r in con.execute(
            "SELECT photo_id FROM rejected WHERE aesthetic_id = ?", (aesthetic_id,))}

    def used(con, posts) -> set[int]:
        return {photo for post in posts for photo, _ in slides_of(con, post)}

    def show_posts(con, aesthetic_id: int, **extra) -> dict:
        """Everything the Post page shows. Saves what was changed before it."""
        alone = single(con, aesthetic_id)
        con.commit()
        library = load_library(con)
        found, taste = matches(con, aesthetic_id, library), Taste(con, aesthetic_id, library)
        why = why_off(con, aesthetic_id, taste)

        def show(post_id: int) -> dict:
            slides = [{"photo": p, "locked": lock, "match": found.get(p), "why_off": why(p)}
                      for p, lock in slides_of(con, post_id)]
            known = [s["match"] for s in slides if s["match"] is not None]
            return {"id": post_id, "slides": slides, "match": float(np.mean(known)) if known else None}

        posts = [show(p) for p in profile(con, aesthetic_id)]
        return {"single": show(alone), "profile": [p for p in posts if p["slides"]],
                "knows_cutoff": taste.knows_cutoff, **extra}

    def find_post(con, post_id: int):
        row = con.execute("SELECT * FROM posts WHERE id = ?", (post_id,)).fetchone()
        if not row:
            raise HTTPException(409, "That post is gone. Open this page again.")
        return row

    @app.get("/api/aesthetics/{aesthetic_id}/posts")
    def get_posts(aesthetic_id: int, con=db):
        find(con, aesthetic_id)
        return show_posts(con, aesthetic_id)

    @app.post("/api/aesthetics/{aesthetic_id}/single")
    def build_single(aesthetic_id: int, body: PostSize, con=db):
        """Build the single post again around its locked slides."""
        find(con, aesthetic_id)
        post_id = single(con, aesthetic_id)
        locked = [photo for photo, lock in slides_of(con, post_id) if lock]
        post = build(con, Taste(con, aesthetic_id, load_library(con)), body.slides, locked,
                     rejected(con, aesthetic_id), body.fill)
        save_slides(con, post_id, [(p, p in locked) for p in post.photos])
        return show_posts(con, aesthetic_id, proven_best=post.proven_best)

    @app.post("/api/aesthetics/{aesthetic_id}/profile")
    def build_profile(aesthetic_id: int, body: ProfileSize, con=db):
        """Plan the whole profile again around the locked slides."""
        find(con, aesthetic_id)
        library, drafts, locked = load_library(con), [], set()
        here = library.index()
        for post_id in profile(con, aesthetic_id):
            slides = slides_of(con, post_id)
            keep = [p for p, lock in slides if lock and p in here]
            if keep:
                locked |= set(keep)
                drafts.append(Draft(keep, keep[0] if keep[0] == slides[0][0] else None,
                                    len(keep) == len(slides), post_id))
        drafts += [Draft() for _ in range(body.posts - len(drafts))]
        drafts, proven = plan(con, Taste(con, aesthetic_id, library), drafts, body.slides,
                              rejected(con, aesthetic_id), body.fill)
        save_profile(con, aesthetic_id, save_drafts(con, aesthetic_id, drafts, locked))
        return show_posts(con, aesthetic_id, proven_best=proven)

    @app.post("/api/aesthetics/{aesthetic_id}/profile/more")
    def add_posts(aesthetic_id: int, body: ProfileSize, con=db):
        """Add posts above the ones already planned, which stay as they are."""
        find(con, aesthetic_id)
        now = [p for p in profile(con, aesthetic_id) if slides_of(con, p)]
        room = MAX_POSTS - len(now)
        if room <= 0:
            raise HTTPException(409, f"A profile can hold {MAX_POSTS} posts. Remove one to add another.")
        taste = Taste(con, aesthetic_id, load_library(con))
        drafts, proven = plan(con, taste, [Draft() for _ in range(min(room, body.posts))], body.slides,
                              rejected(con, aesthetic_id) | lookalikes(taste, used(con, now)), body.fill,
                              [slides_of(con, p)[0][0] for p in now])
        save_profile(con, aesthetic_id, save_drafts(con, aesthetic_id, drafts, set()) + now)
        return show_posts(con, aesthetic_id, added=len(drafts), proven_best=proven)

    @app.put("/api/aesthetics/{aesthetic_id}/profile")
    def arrange_profile(aesthetic_id: int, body: PostOrder, con=db):
        """Save a new order, or remove posts."""
        find(con, aesthetic_id)
        if len(set(body.posts)) != len(body.posts) or not set(body.posts) <= set(profile(con, aesthetic_id)):
            raise HTTPException(409, "Your profile changed in the meantime. Open this page again.")
        save_profile(con, aesthetic_id, body.posts)
        return show_posts(con, aesthetic_id)

    @app.post("/api/posts/{post_id}/swap")
    def swap_slide(post_id: int, body: Swap, con=db):
        """Replace one slide with the best alternative and leave the rest alone."""
        row = find_post(con, post_id)
        aesthetic_id, slides = row["aesthetic_id"], slides_of(con, post_id)
        if body.photo not in dict(slides):
            raise HTTPException(409, "The post changed in the meantime. Open this page again.")
        others = [photo for photo, _ in slides if photo != body.photo]
        taste = Taste(con, aesthetic_id, load_library(con))
        out = rejected(con, aesthetic_id) | {body.photo}
        if row["position"] is not None:  # no photo appears twice in the profile
            out |= lookalikes(taste, used(con, set(profile(con, aesthetic_id)) - {post_id}))
        for fill in (False, True):  # a photo that fits if there is one, else the closest
            new = [p for p in build(con, taste, len(slides), others, out, fill).photos if p not in others]
            if new:
                break
        if not new:
            return show_posts(con, aesthetic_id, swapped=None)
        reject(con, aesthetic_id, [body.photo])
        save_slides(con, post_id, [(new[0], False) if photo == body.photo else (photo, lock)
                                   for photo, lock in slides])
        return show_posts(con, aesthetic_id, swapped=new[0])

    @app.put("/api/posts/{post_id}")
    def arrange_post(post_id: int, body: Slides, con=db):
        """Save a new order, new locks, or a shorter post."""
        row = find_post(con, post_id)
        before, after = {p for p, _ in slides_of(con, post_id)}, [s.photo for s in body.slides]
        if len(set(after)) != len(after) or not set(after) <= before:
            raise HTTPException(409, "The post changed in the meantime. Open this page again.")
        reject(con, row["aesthetic_id"], before - set(after))
        save_slides(con, post_id, [(s.photo, s.locked) for s in body.slides])
        return show_posts(con, row["aesthetic_id"])

    @app.post("/api/posts/{post_id}/photos")
    def add_to_post(post_id: int, body: Photos, con=db):
        """Put your own photos at the end of a post, locked so they stay."""
        row = find_post(con, post_id)
        aesthetic_id, slides = row["aesthetic_id"], slides_of(con, post_id)
        taken = dict(slides).keys() | (used(con, profile(con, aesthetic_id)) if row["position"] is not None else set())
        real = {r["id"] for r in con.execute("SELECT id FROM photos WHERE missing = 0")}
        new = [p for p in dict.fromkeys(body.photos) if p in real and p not in taken][:MAX_SLIDES - len(slides)]
        # You chose them by hand, which beats the clean-up rules and earlier removals.
        con.executemany("INSERT OR REPLACE INTO decisions (photo_id, choice) VALUES (?, 'keep')", [(p,) for p in new])
        con.executemany("DELETE FROM rejected WHERE aesthetic_id = ? AND photo_id = ?", [(aesthetic_id, p) for p in new])
        save_slides(con, post_id, slides + [(p, True) for p in new])
        return show_posts(con, aesthetic_id, added=len(new))

    @app.delete("/api/aesthetics/{aesthetic_id}/{which}")
    def start_over(aesthetic_id: int, which: Literal["single", "profile"], con=db):
        find(con, aesthetic_id)
        con.execute("DELETE FROM rejected WHERE aesthetic_id = ?", (aesthetic_id,))
        if which == "single":
            save_slides(con, single(con, aesthetic_id), [])
        else:
            save_profile(con, aesthetic_id, [])
        return show_posts(con, aesthetic_id)

    # --- Results ---

    @app.get("/api/aesthetics/{aesthetic_id}/ranking")
    def ranking(aesthetic_id: int, con=db):
        find(con, aesthetic_id)
        taste = Taste(con, aesthetic_id, load_library(con))
        found = matches(con, aesthetic_id, taste.library)
        return {"photos": [{**p, "match": found.get(p["id"])} for p in taste.ranking()],
                "test": taste.report(), "answered": taste.answered, "has_vibe": taste.has_vibe,
                "match": float(np.mean(list(found.values()))) if found else None,
                "examples_match": examples_match(reference_styles(con, aesthetic_id))}

    return app


# --- Previews ---

def preview_file(data_dir: Path, photo_id: int, version: int, size: str) -> Path:
    return data_dir / "cache" / f"{photo_id}-{version}-{size}.jpg"


def edit_mark(sliders: str | None) -> str:
    """Different for every edit, so that no old picture is shown from a cache."""
    return f"-e{hashlib.sha256(sliders.encode()).hexdigest()[:10]}" if sliders else ""


def edited_preview(original: Path, edits: dict[str, float]) -> Path:
    file = original.with_name(f"{original.stem}{edit_mark(json.dumps(edits))}.jpg")
    if not file.exists():
        with Image.open(original) as im:
            part = file.with_name(f"{file.name}.{secrets.token_hex(4)}.part")
            apply_edits(im, edits).save(part, "JPEG", quality=88, icc_profile=im.info.get("icc_profile"))
        part.replace(file)
    return file


def make_previews(data_dir: Path, photo_id: int, path: str, version: int) -> None:
    """Write every size at once. Decoding a HEIC photo takes about a second, so
    it should happen once, and before anyone is waiting for it."""
    with Image.open(path) as im:
        profile = im.info.get("icc_profile")  # iPhone photos use a wider color range
        im.draft("RGB", (SIZES["large"], SIZES["large"]))
        im = ImageOps.exif_transpose(im).convert("RGB")
    (data_dir / "cache").mkdir(parents=True, exist_ok=True)
    for name, size in SIZES.items():  # largest first; each is made from the one before
        im.thumbnail((size, size), Image.Resampling.LANCZOS)
        target = preview_file(data_dir, photo_id, version, name)
        part = target.with_name(f"{target.name}.{secrets.token_hex(4)}.part")
        im.save(part, "JPEG", quality=85, icc_profile=profile)
        part.replace(target)


def prepare_previews(data_dir: Path) -> threading.Thread:
    """Make all missing previews in the background, clean photos first."""
    def work():
        con = connect(data_dir)
        rows = con.execute("""SELECT id, path, mtime_ns FROM photos WHERE missing = 0
            ORDER BY id NOT IN (SELECT id FROM clean_photos), taken_at DESC""").fetchall()
        con.close()

        def one(row):
            if all(preview_file(data_dir, row["id"], row["mtime_ns"], s).exists() for s in SIZES):
                return
            try:
                make_previews(data_dir, row["id"], row["path"], row["mtime_ns"])
            except Exception:
                pass  # the page shows a gap for a photo that can't be read
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(one, rows))

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    return thread
