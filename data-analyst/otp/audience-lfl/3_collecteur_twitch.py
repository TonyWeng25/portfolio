"""
Relevé périodique de l'audience Twitch (viewers en direct) pour une liste de chaînes, stocké dans SQLite.

Pourquoi : l'API Twitch ne donne que l'audience *du moment*, pas d'historique. Pour étudier l'audience des
diffusions françaises, il faut donc "photographier" l'audience toutes les 5 minutes pendant les compétitions.

Prérequis :
    - créer une application sur https://dev.twitch.tv/console (gratuit) -> Client ID et Client Secret
    - pip install requests

Usage :
    export TWITCH_CLIENT_ID="..."
    export TWITCH_CLIENT_SECRET="..."
    export CHANNELS="otplol_,autre_chaine"   # logins Twitch, séparés par des virgules
    python twitch_collect.py                  # laisser tourner pendant les matchs (Ctrl+C pour arrêter)

Variante sans laisser son PC allumé : une GitHub Action planifiée (cron toutes les 5 min) qui lance un seul relevé
avec POLL_SECONDS=0 et committe le fichier .db ou un CSV.
"""
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

import requests

CLIENT_ID = os.environ.get("TWITCH_CLIENT_ID")
CLIENT_SECRET = os.environ.get("TWITCH_CLIENT_SECRET")
CHANNELS = [c.strip().lower() for c in os.environ.get("CHANNELS", "").split(",") if c.strip()]
POLL_SECONDS = int(os.environ.get("POLL_SECONDS", "300"))  # 0 = un seul relevé puis arrêt
DB_PATH = os.environ.get("DB_PATH", "audience.db")

if not (CLIENT_ID and CLIENT_SECRET and CHANNELS):
    sys.exit("Définis TWITCH_CLIENT_ID, TWITCH_CLIENT_SECRET et CHANNELS (voir l'en-tête du fichier).")


def get_token():
    r = requests.post(
        "https://id.twitch.tv/oauth2/token",
        data={"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "grant_type": "client_credentials"},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["access_token"]


def init_db(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS snapshots (
            ts_utc        TEXT,     -- ISO 8601, UTC
            channel       TEXT,
            viewer_count  INTEGER,
            game_name     TEXT,
            title         TEXT,
            started_at    TEXT,
            PRIMARY KEY (ts_utc, channel)
        )
        """
    )


def snapshot(conn, token):
    params = [("user_login", c) for c in CHANNELS[:100]]
    r = requests.get(
        "https://api.twitch.tv/helix/streams",
        params=params,
        headers={"Client-Id": CLIENT_ID, "Authorization": f"Bearer {token}"},
        timeout=30,
    )
    if r.status_code == 401:
        return None  # token expiré
    r.raise_for_status()
    ts = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    live = r.json().get("data", [])
    for s in live:
        conn.execute(
            "INSERT OR IGNORE INTO snapshots VALUES (?,?,?,?,?,?)",
            (ts, s["user_login"].lower(), s["viewer_count"], s.get("game_name"), s.get("title"), s.get("started_at")),
        )
    conn.commit()
    return len(live)


def main():
    conn = sqlite3.connect(DB_PATH)
    init_db(conn)
    token = get_token()
    while True:
        try:
            n = snapshot(conn, token)
            if n is None:
                token = get_token()
                continue
            print(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {n} chaîne(s) en direct")
        except requests.RequestException as e:
            print("Erreur réseau, nouvel essai au prochain cycle :", e)
        if POLL_SECONDS <= 0:
            break
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
