"""The phone page and the small API behind it."""
import json
import secrets
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from .db import connect
from .features import open_small
from .style import measure_style, read_description, split_grid
from .taste import TEST_EVERY, Taste, load_library

STATIC = Path(__file__).parent / "static"
SIZES = {"thumb": 400, "large": 1600}
MAX_UPLOAD = 40 * 2 ** 20


class Decision(BaseModel):
    choice: Literal["keep", "drop"] | None  # None clears the decision


class AestheticIn(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    description: str = Field("", max_length=1000)


class Answer(BaseModel):
    winner: int | None  # None means "can't decide"


def load_key(data_dir: Path) -> str:
    """The secret in the page's link. Without it, nobody on the Wi-Fi gets in."""
    data_dir.mkdir(parents=True, exist_ok=True)
    file = data_dir / "key.txt"
    if not file.exists():
        file.write_text(secrets.token_urlsafe(16))
    return file.read_text().strip()


def create_app(data_dir: Path) -> FastAPI:
    key = load_key(data_dir)

    def require_key(request: Request):
        given = request.query_params.get("key", "")
        if not secrets.compare_digest(given.encode(), key.encode()):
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

    @app.get("/icon.png")
    def icon():
        im = Image.new("RGB", (180, 180), "#20302b")
        for x, y, color in ((34, 46, "#d9a06b"), (62, 62, "#8fb8a8"), (90, 78, "#f3ead9")):
            im.paste(color, (x, y, x + 58, y + 58))
        out = BytesIO()
        im.save(out, "PNG")
        return Response(out.getvalue(), media_type="image/png")

    # --- Photos ---

    @app.get("/api/photos")
    def photos(con=db):
        rows = con.execute("""
            SELECT p.id, p.taken_at, p.mtime_ns AS version, d.choice,
                   GROUP_CONCAT(f.flag) AS flags, MAX(f.similar_to) AS similar_to
            FROM photos p
            LEFT JOIN flags f ON f.photo_id = p.id
            LEFT JOIN decisions d ON d.photo_id = p.id
            WHERE p.missing = 0
            GROUP BY p.id
            ORDER BY p.taken_at IS NULL, p.taken_at DESC, p.id DESC""")
        return [{**dict(r), "version": str(r["version"]),
                 "flags": r["flags"].split(",") if r["flags"] else []} for r in rows]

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
    def image(photo_id: int, size: Literal["thumb", "large"], con=db):
        row = con.execute("SELECT path, mtime_ns FROM photos WHERE id = ? AND missing = 0",
                          (photo_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        cached = data_dir / "cache" / f"{photo_id}-{row['mtime_ns']}-{size}.jpg"
        if not cached.exists():
            try:
                make_preview(Path(row["path"]), cached, SIZES[size])
            except OSError:
                raise HTTPException(404, "The original file could not be read.")
        return FileResponse(cached, headers={"Cache-Control": "private, max-age=604800"})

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

    async def upload(request: Request) -> bytes:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, "That image is too big.")
        return bytes(data)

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

    def next_question(con, aesthetic_id: int) -> dict:
        find(con, aesthetic_id)
        library = load_library(con)
        here = library.index()
        answered = con.execute("SELECT COUNT(*) FROM pairs WHERE aesthetic_id = ? AND answered_at IS NOT NULL",
                               (aesthetic_id,)).fetchone()[0]
        open_question = con.execute("SELECT * FROM pairs WHERE aesthetic_id = ? AND answered_at IS NULL "
                                    "ORDER BY id LIMIT 1", (aesthetic_id,)).fetchone()
        if open_question and not (open_question["photo_a"] in here and open_question["photo_b"] in here):
            # You hid one of its photos since, so ask something else.
            con.execute("DELETE FROM pairs WHERE id = ?", (open_question["id"],))
            open_question = None
        if not open_question:
            asked = {frozenset((r["photo_a"], r["photo_b"])) for r in con.execute(
                "SELECT photo_a, photo_b FROM pairs WHERE aesthetic_id = ?", (aesthetic_id,))}
            is_test = answered % TEST_EVERY == TEST_EVERY - 1
            pair = Taste(con, aesthetic_id, library).next_pair(asked, is_test, np.random.default_rng())
            if pair:
                new = con.execute("INSERT INTO pairs (aesthetic_id, photo_a, photo_b, is_test) "
                                  "VALUES (?, ?, ?, ?)", (aesthetic_id, *pair, int(is_test))).lastrowid
                open_question = con.execute("SELECT * FROM pairs WHERE id = ?", (new,)).fetchone()
        con.commit()
        question = open_question and {"id": open_question["id"], "a": open_question["photo_a"],
                                      "b": open_question["photo_b"]}
        return {"answered": answered, "question": question, "photos": len(library.ids)}

    @app.post("/api/aesthetics/{aesthetic_id}/question")
    def question(aesthetic_id: int, con=db):
        return next_question(con, aesthetic_id)

    @app.put("/api/pairs/{pair_id}")
    def answer(pair_id: int, body: Answer, con=db):
        row = con.execute("SELECT * FROM pairs WHERE id = ?", (pair_id,)).fetchone()
        if not row:
            raise HTTPException(404)
        if body.winner not in (None, row["photo_a"], row["photo_b"]):
            raise HTTPException(422)
        con.execute("UPDATE pairs SET winner = ?, answered_at = strftime('%Y-%m-%d %H:%M:%f', 'now') "
                    "WHERE id = ?", (body.winner, pair_id))
        con.commit()
        return next_question(con, row["aesthetic_id"])

    @app.post("/api/aesthetics/{aesthetic_id}/undo")
    def undo(aesthetic_id: int, con=db):
        con.execute("DELETE FROM pairs WHERE aesthetic_id = ? AND answered_at IS NULL", (aesthetic_id,))
        con.execute("""UPDATE pairs SET winner = NULL, answered_at = NULL WHERE id =
            (SELECT id FROM pairs WHERE aesthetic_id = ? ORDER BY answered_at DESC, id DESC LIMIT 1)""",
                    (aesthetic_id,))
        con.commit()
        return next_question(con, aesthetic_id)

    @app.get("/api/aesthetics/{aesthetic_id}/ranking")
    def ranking(aesthetic_id: int, con=db):
        find(con, aesthetic_id)
        taste = Taste(con, aesthetic_id, load_library(con))
        return {"photos": taste.ranking(), "test": taste.report(), "answered": taste.answered,
                "has_vibe": taste.has_vibe}

    return app


def make_preview(source: Path, target: Path, size: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as im:
        profile = im.info.get("icc_profile")  # iPhone photos use a wider color range
        im.draft("RGB", (size, size))
        im = ImageOps.exif_transpose(im)
        im.thumbnail((size, size))
        im = im.convert("RGB")
    part = target.with_name(f"{target.name}.{secrets.token_hex(4)}.part")
    im.save(part, "JPEG", quality=85, icc_profile=profile)
    part.replace(target)
