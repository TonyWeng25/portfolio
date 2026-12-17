"""Schéma SQLite partagé par riot_collect.py, make_demo_db.py et preshow_build.py."""

SCHEMA = """
CREATE TABLE IF NOT EXISTS matches (
    match_id     TEXT PRIMARY KEY,
    game_start   INTEGER,      -- horodatage en millisecondes
    duration_s   INTEGER,
    patch        TEXT,         -- ex. 16.22
    queue_id     INTEGER
);
CREATE TABLE IF NOT EXISTS participants (
    match_id         TEXT,
    puuid            TEXT,
    is_me            INTEGER,
    team_id          INTEGER,
    position         TEXT,     -- TOP, JUNGLE, MIDDLE, BOTTOM, UTILITY
    champion         TEXT,
    win              INTEGER,
    kills            INTEGER,
    deaths           INTEGER,
    assists          INTEGER,
    cs               INTEGER,  -- sbires + monstres neutres
    gold             INTEGER,
    damage           INTEGER,  -- dégâts aux champions
    team_damage_pct  REAL,     -- part des dégâts de l'équipe (0-1)
    kill_part        REAL,     -- participation aux kills (0-1)
    vision_score     INTEGER,
    first_blood      INTEGER,  -- 1 si kill ou assist sur le premier sang
    gold_15          INTEGER,  -- valeurs à 15:00, lues dans la timeline
    cs_15            INTEGER,
    xp_15            INTEGER,
    PRIMARY KEY (match_id, puuid)
);
CREATE TABLE IF NOT EXISTS rank (
    queue        TEXT PRIMARY KEY,
    tier         TEXT,
    division     TEXT,
    lp           INTEGER,
    wins         INTEGER,
    losses       INTEGER,
    fetched_at   TEXT
);
"""
