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

-- How each photo looks (stage 2). Together with brightness, contrast,
-- saturation and warmth in features, these are the "style" numbers.
CREATE TABLE IF NOT EXISTS style (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    vividness   REAL NOT NULL,     -- strength of the most colorful part
    dark        REAL NOT NULL,     -- share of the photo that is near black
    light       REAL NOT NULL,     -- share that is near white
    clutter     REAL NOT NULL      -- share that has detail in it
);

-- The image model's 768 numbers for each photo, as 32-bit floats.
CREATE TABLE IF NOT EXISTS embeddings (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    model       TEXT NOT NULL,
    vector      BLOB NOT NULL
);

-- Your edits. The photo file itself never changes; `style` is how it looks edited.
CREATE TABLE IF NOT EXISTS edits (
    photo_id    INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    sliders     TEXT NOT NULL,     -- JSON, for example {"Brightness": 1.5}
    style       TEXT NOT NULL,     -- the eight style numbers, as JSON
    edited_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- An aesthetic is a name, a description, and example images.
CREATE TABLE IF NOT EXISTS aesthetics (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS reference_images (
    id           INTEGER PRIMARY KEY,
    aesthetic_id INTEGER NOT NULL REFERENCES aesthetics(id) ON DELETE CASCADE,
    file         TEXT NOT NULL,
    style        TEXT NOT NULL      -- the style numbers, as JSON
);

-- Every "which fits better?" question. One in five is a test question: its
-- photos are picked at random and its answer is never used for learning.
CREATE TABLE IF NOT EXISTS pairs (
    id           INTEGER PRIMARY KEY,
    aesthetic_id INTEGER NOT NULL REFERENCES aesthetics(id) ON DELETE CASCADE,
    photo_a      INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    photo_b      INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    is_test      INTEGER NOT NULL,
    winner       INTEGER,           -- NULL if no photo was picked
    answered_at  TEXT,
    neither      INTEGER NOT NULL DEFAULT 0,  -- 1 = "neither fits"
    offered_neither INTEGER NOT NULL DEFAULT 0,  -- 0 for answers from before that button
    CHECK (photo_a <> photo_b AND (winner IS NULL OR winner IN (photo_a, photo_b)))
);
CREATE INDEX IF NOT EXISTS pairs_aesthetic ON pairs (aesthetic_id, answered_at);

-- The posts being put together. Each aesthetic has one post that stands alone
-- (its position is NULL) and a profile of posts, numbered from the top left.
CREATE TABLE IF NOT EXISTS posts (
    id           INTEGER PRIMARY KEY,
    aesthetic_id INTEGER NOT NULL REFERENCES aesthetics(id) ON DELETE CASCADE,
    position     INTEGER
);
CREATE UNIQUE INDEX IF NOT EXISTS posts_single ON posts (aesthetic_id) WHERE position IS NULL;
-- The slides of each post in order. Position 0 is the cover.
CREATE TABLE IF NOT EXISTS post_slides (
    post_id      INTEGER NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    position     INTEGER NOT NULL,
    photo_id     INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    locked       INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (post_id, photo_id)
);
-- Photos you swapped out or removed, so they are not suggested again.
CREATE TABLE IF NOT EXISTS rejected (
    aesthetic_id INTEGER NOT NULL REFERENCES aesthetics(id) ON DELETE CASCADE,
    photo_id     INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    PRIMARY KEY (aesthetic_id, photo_id)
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
    upgrade(con)
    return con


def upgrade(con: sqlite3.Connection) -> None:
    """Bring a database from an earlier version up to date."""
    have = {r["name"] for r in con.execute("PRAGMA table_info(pairs)")}
    for column in ("neither", "offered_neither"):
        if column not in have:
            con.execute(f"ALTER TABLE pairs ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
    if con.execute("SELECT 1 FROM sqlite_master WHERE name = 'slides'").fetchone():
        # There used to be a single post for each aesthetic.
        con.executescript("""
            BEGIN IMMEDIATE;
            INSERT OR IGNORE INTO posts (aesthetic_id) SELECT DISTINCT aesthetic_id FROM slides;
            INSERT OR IGNORE INTO post_slides SELECT p.id, s.position, s.photo_id, s.locked
                FROM slides s JOIN posts p ON p.aesthetic_id = s.aesthetic_id AND p.position IS NULL;
            DROP TABLE slides;
            COMMIT;""")
