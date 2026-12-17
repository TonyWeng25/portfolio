"""
Étape 1 du préshow : récupère tes parties classées (solo/duo et flex, EUW) via l'API Riot
et les range dans une base SQLite (lol_games.db), avec les valeurs à 15 minutes de chaque joueur
(or, CS, XP) pour calculer les écarts face à l'adversaire direct, comme dans les stats pros.

Prérequis
    pip install requests
    Clé de développement gratuite : https://developer.riotgames.com (connexion avec ton compte Riot).
    Elle expire au bout de 24 h : régénère-la si le script répond 403.

Lancement
    macOS / Linux :          export RIOT_API_KEY="RGAPI-..."   puis   python riot_collect.py
    Windows (PowerShell) :   $env:RIOT_API_KEY="RGAPI-..."     puis   python riot_collect.py

Le script reprend là où il s'est arrêté : relance-le sans risque, il ne retélécharge rien.
À la fin, il télécharge aussi les images des champions (Data Dragon, CDN public de Riot, sans clé)
dans le dossier assets_lol/ : icônes, splash arts et images de chargement.
Pour ne télécharger que les images :  python riot_collect.py --assets-only
Deux requêtes par partie (détail + timeline) : avec une clé de développement (100 requêtes / 2 min),
compte environ 2,5 minutes par tranche de 100 parties.
"""
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone

import requests

from riot_collect_schema import SCHEMA

GAME_NAME = "Saffronyx"
TAG_LINE = "BANG"
ROUTING = "europe"         # routage régional EUW (account-v1, match-v5)
PLATFORM = "euw1"          # plateforme EUW (league-v4)
QUEUES = [420, 440, 710]      # parties classées : solo/duo (420), flex (440) et 5s, file premade 5v5 (710)
DB_PATH = "lol_games.db"
MAX_MATCHES = 400

ASSETS_ONLY = "--assets-only" in sys.argv
API_KEY = os.environ.get("RIOT_API_KEY")
if not API_KEY and not ASSETS_ONLY:
    sys.exit("Variable d'environnement RIOT_API_KEY manquante (voir l'en-tête du fichier).")

session = requests.Session()
session.headers.update({"X-Riot-Token": API_KEY or ""})


def get(url, params=None):
    """GET avec gestion du rate limit (429) et des erreurs serveur passagères."""
    for attempt in range(6):
        r = session.get(url, params=params, timeout=30)
        if r.status_code == 200:
            time.sleep(0.06)
            return r.json()
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", "10"))
            print(f"  limite de requêtes atteinte, pause {wait} s")
            time.sleep(wait + 1)
            continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code in (401, 403):
            sys.exit("Clé API refusée ou expirée : régénère-la sur developer.riotgames.com.")
        if r.status_code == 404:
            return None
        r.raise_for_status()
    sys.exit(f"Échecs répétés sur {url}")


def frame_at_15(timeline):
    """Renvoie {participantId: (or, cs, xp)} à 15:00, ou {} si la partie a duré moins de 15 minutes."""
    frames = (timeline or {}).get("info", {}).get("frames", [])
    if len(frames) <= 15:
        return {}
    out = {}
    for pid, f in frames[15]["participantFrames"].items():
        out[int(pid)] = (f.get("totalGold"), (f.get("minionsKilled") or 0) + (f.get("jungleMinionsKilled") or 0),
                         f.get("xp"))
    return out


def fetch_assets(db_path=DB_PATH, out="assets_lol", n_splash=8):
    """Images Data Dragon : icône de chaque champion joué ou affronté, splash et chargement des plus joués."""
    from pathlib import Path
    conn = sqlite3.connect(db_path)
    mine = [r[0] for r in conn.execute(
        "SELECT champion FROM participants WHERE is_me = 1 GROUP BY champion ORDER BY COUNT(*) DESC")]
    others = [r[0] for r in conn.execute("SELECT DISTINCT champion FROM participants WHERE is_me = 0")]
    conn.close()
    version = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=20).json()[0]
    jobs = [(f"https://ddragon.leagueoflegends.com/cdn/{version}/img/champion/{c}.png", f"icon/{c}.png")
            for c in dict.fromkeys(mine + others)]
    for c in mine[:n_splash]:
        jobs.append((f"https://ddragon.leagueoflegends.com/cdn/img/champion/splash/{c}_0.jpg", f"splash/{c}.jpg"))
        jobs.append((f"https://ddragon.leagueoflegends.com/cdn/img/champion/loading/{c}_0.jpg", f"loading/{c}.jpg"))
    done = 0
    for url, rel in jobs:
        path = Path(out) / rel
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(url, timeout=30)
        if r.status_code == 200:
            path.write_bytes(r.content)
            done += 1
    print(f"Images : {done} téléchargées dans {out}/ (Data Dragon {version}).")


def main():
    if ASSETS_ONLY:
        fetch_assets()
        return
    base = f"https://{ROUTING}.api.riotgames.com"
    acc = get(f"{base}/riot/account/v1/accounts/by-riot-id/{GAME_NAME}/{TAG_LINE}")
    if not acc:
        sys.exit("Riot ID introuvable : vérifie le nom et le tag.")
    me = acc["puuid"]
    print(f"Compte trouvé : {acc.get('gameName')}#{acc.get('tagLine')}")

    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)

    # Rang actuel
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for e in get(f"https://{PLATFORM}.api.riotgames.com/lol/league/v4/entries/by-puuid/{me}") or []:
        conn.execute("INSERT OR REPLACE INTO rank VALUES (?,?,?,?,?,?,?)",
                     (e["queueType"], e["tier"], e["rank"], e["leaguePoints"], e["wins"], e["losses"], now))
    conn.commit()

    known = {r[0] for r in conn.execute("SELECT match_id FROM matches")}
    ids = []
    for queue in QUEUES:
        start = 0
        while start < MAX_MATCHES:
            batch = get(f"{base}/lol/match/v5/matches/by-puuid/{me}/ids",
                        params={"queue": queue, "start": start, "count": 100})
            if not batch:
                break
            ids += batch
            start += 100
            if len(batch) < 100:
                break
    todo = [m for m in ids if m not in known]
    print(f"{len(ids)} parties classées trouvées, {len(todo)} à télécharger.")

    for i, mid in enumerate(todo, 1):
        m = get(f"{base}/lol/match/v5/matches/{mid}")
        if not m or m["info"].get("gameDuration", 0) < 300:      # remakes ignorés
            continue
        info = m["info"]
        at15 = frame_at_15(get(f"{base}/lol/match/v5/matches/{mid}/timeline"))
        patch = ".".join(info.get("gameVersion", "0.0").split(".")[:2])
        conn.execute("INSERT OR IGNORE INTO matches VALUES (?,?,?,?,?)",
                     (mid, info.get("gameStartTimestamp") or info.get("gameCreation"),
                      info.get("gameDuration"), patch, info.get("queueId")))
        for p in info["participants"]:
            ch = p.get("challenges") or {}
            g15, cs15, xp15 = at15.get(p.get("participantId"), (None, None, None))
            conn.execute(
                "INSERT OR IGNORE INTO participants VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (mid, p["puuid"], int(p["puuid"] == me), p.get("teamId"), p.get("teamPosition"),
                 p.get("championName"), int(bool(p.get("win"))), p.get("kills"), p.get("deaths"),
                 p.get("assists"),
                 (p.get("totalMinionsKilled") or 0) + (p.get("neutralMinionsKilled") or 0),
                 p.get("goldEarned"), p.get("totalDamageDealtToChampions"),
                 ch.get("teamDamagePercentage"), ch.get("killParticipation"), p.get("visionScore"),
                 int(bool(p.get("firstBloodKill") or p.get("firstBloodAssist"))), g15, cs15, xp15),
            )
        if i % 20 == 0:
            conn.commit()
            print(f"  {i}/{len(todo)}")
    conn.commit()
    n = conn.execute("SELECT COUNT(*) FROM matches").fetchone()[0]
    conn.close()
    print(f"Terminé : {n} parties dans {DB_PATH}.")
    fetch_assets()
    print("Étape suivante : python preshow_build.py")


if __name__ == "__main__":
    main()
