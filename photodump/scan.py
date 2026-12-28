"""Load a folder into the database. Only new or changed files are read.

The photo folder is only ever read, never written to.
"""
import os
import sqlite3
from pathlib import Path

import numpy as np

from .edits import edits_of, save_edits
from .features import open_small, read_photo
from .flags import rebuild_flags
from .model import NAME, ImageModel
from .style import measure_style

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}
# Windows marks cloud files that are only placeholders. Opening one would
# download it, so we skip and count them instead.
NOT_DOWNLOADED = 0x00001000 | 0x00040000 | 0x00400000


def is_placeholder(stat: os.stat_result) -> bool:
    return bool(getattr(stat, "st_file_attributes", 0) & NOT_DOWNLOADED)


def scan(con: sqlite3.Connection, folder: Path, progress=lambda done, total: None) -> dict:
    folder = folder.resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder}")

    def stop(error):  # an unreadable subfolder must not look like deleted photos
        raise error
    files = sorted(Path(root) / name for root, _, names in os.walk(folder, onerror=stop)
                   for name in names if Path(name).suffix.lower() in IMAGE_TYPES)

    scan_id = con.execute("INSERT INTO scans (folder) VALUES (?)", (str(folder),)).lastrowid
    known = {r["path"]: r for r in con.execute(
        "SELECT id, path, size_bytes, mtime_ns, missing FROM photos")}
    counts = dict.fromkeys(
        ("added", "updated", "unchanged", "missing", "not_downloaded", "failed"), 0)

    for done, path in enumerate(files, 1):
        old = known.get(str(path))
        try:
            stat = path.stat()
            if old and (old["size_bytes"], old["mtime_ns"]) == (stat.st_size, stat.st_mtime_ns):
                con.execute("UPDATE photos SET missing = 0 WHERE id = ?", (old["id"],))
                counts["unchanged"] += 1
            elif is_placeholder(stat):
                counts["not_downloaded"] += 1
            else:
                meta, feats = read_photo(path)
                save(con, path, stat, meta, feats)
                counts["updated" if old else "added"] += 1
        except Exception as error:  # one bad file must not stop the scan
            counts["failed"] += 1
            con.execute("INSERT INTO scan_errors VALUES (?, ?, ?)",
                        (scan_id, str(path), f"{type(error).__name__}: {error}"))
        if done % 50 == 0:
            con.commit()
        progress(done, len(files))

    present = {str(p) for p in files}
    gone = [r["id"] for p, r in known.items()
            if not r["missing"] and p not in present and Path(p).is_relative_to(folder)]
    con.executemany("UPDATE photos SET missing = 1 WHERE id = ?", [(i,) for i in gone])
    counts["missing"] = len(gone)

    rebuild_flags(con)
    con.execute("""UPDATE scans SET finished_at = CURRENT_TIMESTAMP, added = :added,
        updated = :updated, unchanged = :unchanged, missing = :missing,
        not_downloaded = :not_downloaded, failed = :failed WHERE id = :id""",
                {**counts, "id": scan_id})
    con.commit()
    return counts


def save(con, path: Path, stat, meta: dict, feats: dict) -> None:
    row = {"path": str(path), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
           "missing": 0, **meta}
    photo_id = _upsert(con, "photos", row, key="path", returning="id")
    _upsert(con, "features", {"photo_id": photo_id, **feats}, key="photo_id",
            returning="photo_id")
    # The file changed, so its style and embedding must be measured again.
    con.execute("DELETE FROM style WHERE photo_id = ?", (photo_id,))
    con.execute("DELETE FROM embeddings WHERE photo_id = ?", (photo_id,))


def measure_looks(con: sqlite3.Connection, model: ImageModel | None,
                  progress=lambda done, total: None, batch: int = 8) -> int:
    """Fill in style numbers and embeddings for photos that lack them.

    Without the image model, only the style numbers are filled in.
    Returns how many photos could not be read.
    """
    rows = con.execute("""
        SELECT p.id, p.path, s.photo_id IS NULL AS needs_style
        FROM photos p
        LEFT JOIN style s ON s.photo_id = p.id
        LEFT JOIN embeddings e ON e.photo_id = p.id AND e.model = ?
        WHERE p.missing = 0 AND (s.photo_id IS NULL OR (? AND e.photo_id IS NULL))
        ORDER BY p.id""", (NAME, model is not None)).fetchall()
    failed = 0
    for start in range(0, len(rows), batch):
        group, images = rows[start:start + batch], []
        for row in group:
            try:
                if is_placeholder(os.stat(row["path"])):
                    raise OSError("not downloaded")
                images.append(open_small(Path(row["path"])))
            except Exception:
                images.append(None)
                failed += 1
        good = [(r, im) for r, im in zip(group, images) if im]
        vectors = model.embed([im for _, im in good]) if model and good else [None] * len(good)
        for (row, im), vector in zip(good, vectors):
            if row["needs_style"]:
                if edits := edits_of(con, row["id"]):  # a changed file needs its edited look again
                    save_edits(con, row["id"], edits)
                s = measure_style(im)
                con.execute("INSERT INTO style VALUES (?, ?, ?, ?, ?)",
                            (row["id"], s["vividness"], s["dark"], s["light"], s["clutter"]))
            if vector is not None:
                con.execute("INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?)",
                            (row["id"], NAME, vector.astype(np.float32).tobytes()))
        con.commit()
        progress(min(start + batch, len(rows)), len(rows))
    return failed


def _upsert(con, table: str, row: dict, key: str, returning: str) -> int:
    cols = ", ".join(row)
    marks = ", ".join(f":{c}" for c in row)
    sets = ", ".join(f"{c} = excluded.{c}" for c in row if c != key)
    sql = (f"INSERT INTO {table} ({cols}) VALUES ({marks}) "
           f"ON CONFLICT ({key}) DO UPDATE SET {sets} RETURNING {returning}")
    return con.execute(sql, row).fetchall()[0][0]


def check(con: sqlite3.Connection) -> dict[str, int]:
    """Data quality checks: how many photos have each problem."""
    one = lambda sql: con.execute(sql).fetchone()[0]
    return {
        "photos without a date": one("SELECT COUNT(*) FROM photos WHERE missing = 0 AND taken_at IS NULL"),
        "photos without a location": one("SELECT COUNT(*) FROM photos WHERE missing = 0 AND latitude IS NULL"),
        "photos dated in the future": one("SELECT COUNT(*) FROM photos WHERE missing = 0 "
                                          "AND taken_at > strftime('%Y-%m-%dT%H:%M:%S', 'now', '+1 day')"),
        "photos without measurements": one("SELECT COUNT(*) FROM photos p LEFT JOIN features f "
                                           "ON f.photo_id = p.id WHERE f.photo_id IS NULL"),
    }
