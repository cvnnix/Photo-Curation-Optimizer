"""The SQLite database: schema and connection."""
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS photos (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,
    size_bytes  INTEGER NOT NULL,
    mtime_ns    INTEGER NOT NULL,
    width       INTEGER NOT NULL CHECK (width > 0),
    height      INTEGER NOT NULL CHECK (height > 0),
    format      TEXT NOT NULL,
    taken_at    TEXT,              -- local time from the camera, ISO 8601
    camera      TEXT,
    latitude    REAL CHECK (latitude  BETWEEN -90  AND 90),
    longitude   REAL CHECK (longitude BETWEEN -180 AND 180),
    missing     INTEGER NOT NULL DEFAULT 0   -- 1 = file is gone from the folder
);
CREATE INDEX IF NOT EXISTS photos_taken_at ON photos (taken_at);

-- What we measured from the pixels. One row per photo.
CREATE TABLE IF NOT EXISTS features (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    sharpness   REAL NOT NULL,
    brightness  REAL NOT NULL,     -- 0 black to 1 white
    contrast    REAL NOT NULL,
    saturation  REAL NOT NULL,     -- 0 grey to 1 vivid
    warmth      REAL NOT NULL,     -- above 0 is warm, below 0 is cool
    dhash       TEXT NOT NULL,     -- 64-bit fingerprint, 16 hex digits
    screenshot  INTEGER NOT NULL
);

-- What the rules concluded. Rebuilt on every scan, so rules can change freely.
CREATE TABLE IF NOT EXISTS flags (
    photo_id    INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    flag        TEXT NOT NULL CHECK (flag IN ('blurry', 'screenshot', 'similar')),
    similar_to  INTEGER REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY (photo_id, flag)
);

-- What you decided. Never touched by a scan, and always beats the flags.
CREATE TABLE IF NOT EXISTS decisions (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    choice      TEXT NOT NULL CHECK (choice IN ('keep', 'drop')),
    decided_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- A log of every scan, and of every file that could not be read.
CREATE TABLE IF NOT EXISTS scans (
    id          INTEGER PRIMARY KEY,
    folder      TEXT NOT NULL,
    started_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT,
    added       INTEGER, updated INTEGER, unchanged INTEGER,
    missing     INTEGER, not_downloaded INTEGER, failed INTEGER
);
CREATE TABLE IF NOT EXISTS scan_errors (
    scan_id     INTEGER NOT NULL REFERENCES scans(id) ON DELETE CASCADE,
    path        TEXT NOT NULL,
    reason      TEXT NOT NULL
);

-- The clean set: your decision if you made one, otherwise "has no flags".
CREATE VIEW IF NOT EXISTS clean_photos AS
SELECT p.* FROM photos p
LEFT JOIN decisions d ON d.photo_id = p.id
WHERE p.missing = 0
  AND COALESCE(d.choice = 'keep',
               NOT EXISTS (SELECT 1 FROM flags f WHERE f.photo_id = p.id));
"""


def connect(data_dir: Path) -> sqlite3.Connection:
    data_dir.mkdir(parents=True, exist_ok=True)
    # The web server may open a connection in one thread and use it in another,
    # though never in two at once.
    con = sqlite3.connect(data_dir / "photos.db", timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA journal_mode = WAL")
    con.executescript(SCHEMA)
    return con
