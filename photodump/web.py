"""The phone page and the small API behind it."""
import secrets
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

from . import features  # noqa: F401  (registers HEIC support)
from .db import connect

STATIC = Path(__file__).parent / "static"
SIZES = {"thumb": 400, "large": 1600}


class Decision(BaseModel):
    choice: Literal["keep", "drop"] | None  # None clears the decision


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

    def db():
        con = connect(data_dir)
        try:
            yield con
        finally:
            con.close()

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html", headers={"Referrer-Policy": "no-referrer"})

    @app.get("/icon.png")
    def icon():
        im = Image.new("RGB", (180, 180), "#20302b")
        for x, y, color in ((34, 46, "#d9a06b"), (62, 62, "#8fb8a8"), (90, 78, "#f3ead9")):
            im.paste(color, (x, y, x + 58, y + 58))
        out = BytesIO()
        im.save(out, "PNG")
        return Response(out.getvalue(), media_type="image/png")

    @app.get("/api/photos")
    def photos(con=Depends(db, scope="function")):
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
    def decide(photo_id: int, body: Decision, con=Depends(db, scope="function")):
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
    def image(photo_id: int, size: Literal["thumb", "large"], con=Depends(db, scope="function")):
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
