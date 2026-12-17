"""
Étape 2 du préshow : lit lol_games.db (créée par riot_collect.py) et les images de assets_lol/,
puis génère un PowerPoint au format préshow, avec les stats des plateaux pros (KDA, DPM, CS/min, KP,
part des dégâts, GD@15, CSD@15, premier sang) et des comparaisons : adversaires directs, matchups,
rôles, coéquipiers réguliers, ADC pro, victoires contre défaites, mois par mois.

    pip install python-pptx pandas pillow requests
    python preshow_build.py                    -> Preshow_Saffronyx.pptx

Polices : Bebas Neue (titres), Barlow et Barlow Condensed (texte et chiffres), licence SIL OFL,
dans le dossier fonts/ : installe-les avant d'ouvrir le PowerPoint (double-clic > Installer).
Images : Data Dragon (Riot Games), téléchargées par riot_collect.py, complétées ici si besoin.
"""
import argparse
import io
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PLAYER, TAG = "SAFFRONYX", "#BANG"
MIN_GAMES = 5           # en dessous, un champion, un matchup ou un groupe n'est pas commenté
REGULAR = 5             # coéquipier « régulier » : au moins 5 parties ensemble
ASSETS = Path("assets_lol")
CACHE = Path("cache_preshow")

# Référence pro : Caliste (Karmine Corp), saison 2026, toutes compétitions, d'après gol.gg (consulté le 16/12/2026)
PRO = {"nom": "CALISTE", "equipe": "Karmine Corp · LEC", "kda": 5.1, "csm": 10.6, "dpm": 798.7, "dmg": .283,
       "kp": .646, "gd15": 13, "csd15": 1.2, "csadv": .569, "fb": .238,
       "source": "gol.gg, saison 2026, toutes compétitions (160 parties), consulté le 16/12/2026",
       # meilleur champion : meilleur taux de victoire parmi ses champions joués au moins 10 fois (gol.gg)
       "best": "Yunara", "best_wr": .786, "best_n": 14, "best_kda": 6.8}

TITLE, BODY, NUM = "Bebas Neue", "Barlow", "Barlow Condensed"
INK = RGBColor(0x06, 0x09, 0x12)
PANEL = RGBColor(0x12, 0x18, 0x28)
PANEL2 = RGBColor(0x1C, 0x24, 0x38)
WHITE = RGBColor(0xF5, 0xF7, 0xFA)
MUTED = RGBColor(0xA3, 0xAC, 0xBF)
GOLD = RGBColor(0xF0, 0xB9, 0x4A)
BLUE = RGBColor(0x45, 0x92, 0xFF)
RED = RGBColor(0xFF, 0x52, 0x63)
GREEN = RGBColor(0x2F, 0xD6, 0x8E)

NICE = {"Kaisa": "Kai'Sa", "MissFortune": "Miss Fortune", "KogMaw": "Kog'Maw", "MonkeyKing": "Wukong",
        "Velkoz": "Vel'Koz", "Chogath": "Cho'Gath", "Khazix": "Kha'Zix", "Belveth": "Bel'Veth",
        "KSante": "K'Sante", "RekSai": "Rek'Sai", "TwistedFate": "Twisted Fate", "XinZhao": "Xin Zhao",
        "JarvanIV": "Jarvan IV", "LeeSin": "Lee Sin", "MasterYi": "Master Yi", "DrMundo": "Dr. Mundo",
        "TahmKench": "Tahm Kench", "AurelionSol": "Aurelion Sol", "Nunu": "Nunu & Willump", "Renata": "Renata Glasc"}
ROLES = {"BOTTOM": "ADC", "UTILITY": "Support", "MIDDLE": "Mid", "JUNGLE": "Jungle", "TOP": "Top"}
TIERS = {"IRON": "Fer", "BRONZE": "Bronze", "SILVER": "Argent", "GOLD": "Or", "PLATINUM": "Platine",
         "EMERALD": "Émeraude", "DIAMOND": "Diamant", "MASTER": "Maître", "GRANDMASTER": "Grand Maître",
         "CHALLENGER": "Challenger"}
MONTHS = ["janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."]
MONTHS_FULL = ["Janvier", "Février", "Mars", "Avril", "Mai", "Juin", "Juillet", "Août", "Septembre", "Octobre",
               "Novembre", "Décembre"]


def nice(c):
    return NICE.get(c, c)


def pct(x):
    return f"{x * 100:.0f} %"


def num(x, d=0):
    s = f"{x:,.{d}f}".replace(",", " ").replace(".", ",")
    return s.replace("-", "−")  # vrai signe moins


# =================================================================== données
def load(db):
    c = sqlite3.connect(db)
    df = pd.read_sql("""
        SELECT m.match_id, m.game_start, m.duration_s, m.patch, m.queue_id,
               p.team_id, p.position, p.champion, p.win, p.kills, p.deaths, p.assists, p.cs, p.damage,
               p.team_damage_pct, p.kill_part, p.vision_score, p.first_blood, p.gold_15, p.cs_15, p.xp_15,
               o.champion AS o_champion, o.kills AS o_kills, o.deaths AS o_deaths, o.assists AS o_assists,
               o.cs AS o_cs, o.damage AS o_damage, o.kill_part AS o_kill_part, o.vision_score AS o_vision,
               o.team_damage_pct AS o_dmg_pct, o.gold_15 AS o_gold_15, o.cs_15 AS o_cs_15, o.xp_15 AS o_xp_15
        FROM participants p
        JOIN matches m USING (match_id)
        LEFT JOIN participants o
               ON o.match_id = p.match_id AND o.team_id <> p.team_id
              AND o.position = p.position AND o.position <> ''
        WHERE p.is_me = 1
        ORDER BY m.game_start""", c)
    # coéquipiers réguliers (anonymes) : joueurs vus au moins REGULAR fois dans mon équipe
    mates = pd.read_sql("""
        SELECT t.match_id, t.puuid FROM participants me
        JOIN participants t ON t.match_id = me.match_id AND t.team_id = me.team_id AND t.is_me = 0
        WHERE me.is_me = 1""", c)
    ranks = {q: r for q, *r in c.execute("SELECT queue, tier, division, lp, wins, losses FROM rank")}
    c.close()
    freq = mates.puuid.value_counts()
    regulars = set(freq[freq >= REGULAR].index)
    df["regulars"] = df.match_id.map(mates[mates.puuid.isin(regulars)].groupby("match_id").size()).fillna(0).astype(int)
    df["mins"] = df.duration_s / 60
    df["gd15"] = df.gold_15 - df.o_gold_15
    df["csd15"] = df.cs_15 - df.o_cs_15
    df["date"] = pd.to_datetime(df.game_start, unit="ms", utc=True)
    return df, ranks


def stats(d, side=""):
    """Agrégats d'un ensemble de parties ; side='o_' pour l'adversaire direct."""
    k, de, a = d[f"{side}kills"].sum(), d[f"{side}deaths"].sum(), d[f"{side}assists"].sum()
    mins = d.mins.sum()
    out = {"games": len(d), "kda": (k + a) / max(de, 1),
           "dpm": d["o_damage" if side else "damage"].sum() / mins, "csm": d[f"{side}cs"].sum() / mins,
           "kp": d["o_kill_part" if side else "kill_part"].mean(),
           "dmg": d["o_dmg_pct" if side else "team_damage_pct"].mean(),
           "vspm": d["o_vision" if side else "vision_score"].sum() / mins,
           "gold15": d[f"{side}gold_15"].mean(), "cs15": d[f"{side}cs_15"].mean(), "xp15": d[f"{side}xp_15"].mean()}
    if not side:
        out.update(wr=d.win.mean(), wins=int(d.win.sum()), deaths=d.deaths.mean(), fb=d.first_blood.mean(),
                   gd15=d.gd15.mean(), csd15=d.csd15.mean(), csadv=(d.csd15 > 0).mean())
    return out


def rank_txt(r):
    if not r:
        return "Non classé", ""
    tier, div, lp, w, l = r
    name = TIERS.get(tier, tier.title()) + ("" if tier in ("MASTER", "GRANDMASTER", "CHALLENGER") else f" {div}")
    return name, f"{lp} LP · {w}V – {l}D"


# =================================================================== images
def font(size):
    for f in ("BebasNeue-Regular.ttf", "fonts/BebasNeue-Regular.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def asset(kind, champ):
    """Image Data Dragon (icon, splash, loading) ; téléchargée si absente, sinon vignette de remplacement."""
    ext = "png" if kind == "icon" else "jpg"
    path = ASSETS / kind / f"{champ}.{ext}"
    if not path.exists():
        try:
            import requests
            v = requests.get("https://ddragon.leagueoflegends.com/api/versions.json", timeout=10).json()[0]
            url = {"icon": f"https://ddragon.leagueoflegends.com/cdn/{v}/img/champion/{champ}.png",
                   "splash": f"https://ddragon.leagueoflegends.com/cdn/img/champion/splash/{champ}_0.jpg",
                   "loading": f"https://ddragon.leagueoflegends.com/cdn/img/champion/loading/{champ}_0.jpg"}[kind]
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
        except Exception:
            pass
    if path.exists():
        return path
    size = {"icon": (256, 256), "splash": (1215, 717), "loading": (308, 560)}[kind]
    img = Image.new("RGB", size, (40, 50, 80))
    d = ImageDraw.Draw(img)
    f = font(int(min(size) * .35))
    t = nice(champ)[:2].upper()
    w, h = d.textbbox((0, 0), t, font=f)[2:]
    d.text(((size[0] - w) / 2, (size[1] - h) / 2), t, font=f, fill=(230, 230, 240))
    CACHE.mkdir(exist_ok=True)
    alt = CACHE / f"ph_{kind}_{champ}.{ext}"
    img.save(alt)
    return alt


def backdrop(champ, mode="left", strength=0.85):
    """Fond 1920x1080 : splash art du champion, assombri par un dégradé (texte lisible), façon plateau."""
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"bg_{champ}_{mode}_{int(strength * 100)}.jpg"
    if out.exists():
        return out
    W, H = 1920, 1080
    src = Image.open(asset("splash", champ)).convert("RGB")
    s = max(W / src.width, H / src.height)
    src = src.resize((int(src.width * s) + 1, int(src.height * s) + 1), Image.LANCZOS)
    x0 = (src.width - W) // 2 if mode != "left" else src.width - W
    img = src.crop((x0, (src.height - H) // 2, x0 + W, (src.height - H) // 2 + H))
    if mode == "full":                                   # fond de slide de contenu : flou et sombre
        img = img.filter(ImageFilter.GaussianBlur(6))
        img = ImageEnhance.Brightness(img).enhance(0.55)
    mask = Image.new("L", (W, H))
    md = ImageDraw.Draw(mask)
    for x in range(W):
        if mode == "left":                               # texte à gauche, image visible à droite
            t = max(0.0, 1 - x / (W * 0.78))
            a = int(255 * min(1.0, 0.12 + strength * t ** 0.7))
        else:
            a = int(255 * strength)
        md.line([(x, 0), (x, H)], fill=a)
    dark = Image.new("RGB", (W, H), (6, 9, 18))
    img = Image.composite(dark, img, mask)
    bottom = Image.linear_gradient("L").resize((W, H))       # assombrit le bas pour le pied de page
    img = Image.composite(dark, img, bottom.point(lambda v: int(v * 0.55)))
    img.save(out, quality=88)
    return out


def portrait(champ, w=308, h=560):
    """Image de chargement (portrait) au format carte, coins arrondis."""
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"card_{champ}.png"
    if out.exists():
        return out
    img = Image.open(asset("loading", champ)).convert("RGB").resize((w, h), Image.LANCZOS)
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w - 1, h - 1), radius=18, fill=255)
    img.putalpha(m)
    img.save(out)
    return out


def round_icon(champ, size=256):
    CACHE.mkdir(exist_ok=True)
    out = CACHE / f"icon_{champ}.png"
    if out.exists():
        return out
    img = Image.open(asset("icon", champ)).convert("RGB").resize((size, size), Image.LANCZOS)
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).ellipse((0, 0, size - 1, size - 1), fill=255)
    img.putalpha(m)
    img.save(out)
    return out


# =================================================================== mise en page
class Deck:
    W, H = 13.333, 7.5

    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(self.W), Inches(self.H)
        self.n = 0

    def slide(self, champ, segment=None, title=None, mode="full", strength=0.72, notes=None):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        s.shapes.add_picture(str(backdrop(champ, mode, strength)), 0, 0, Inches(self.W), Inches(self.H))
        self.n += 1
        if segment:
            self.tag(s, segment, 0.6, 0.45)
        if title:
            self.text(s, title.upper(), 0.6, 0.92, 12.1, 0.95, 46, WHITE, font_name=TITLE)
        self.text(s, "PRÉSHOW · PARTIES CLASSÉES EUW", 0.6, 7.05, 8, 0.3, 11, MUTED, bold=True)
        self.text(s, f"{PLAYER}{TAG}", 9.7, 7.05, 3.0, 0.3, 11, MUTED, bold=True, align=PP_ALIGN.RIGHT)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    @staticmethod
    def text(s, txt, x, y, w, h, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             italic=False, font_name=BODY, spacing=None):
        tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = anchor
        for i, line in enumerate(txt if isinstance(txt, list) else [txt]):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = align
            if spacing:
                p.space_after = Pt(spacing)
            runs = line if isinstance(line, list) else [(line, color)]
            for t, col in runs:
                r = p.add_run()
                r.text = t
                f = r.font
                f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font_name
                f.color.rgb = col
        return tb

    def big(self, s, txt, x, y, w, h, size, color, align=PP_ALIGN.LEFT):
        return self.text(s, txt, x, y, w, h, size, color, bold=True, align=align, font_name=NUM)

    @staticmethod
    def box(s, x, y, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08, line=None, alpha=None):
        sh = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
            sh.adjustments[0] = radius
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        if alpha is not None:                            # transparence du remplissage (0-100 000)
            from pptx.oxml.ns import qn
            srgb = sh.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
            a = srgb.makeelement(qn("a:alpha"), {"val": str(int(alpha * 1000))})
            srgb.append(a)
        if line:
            sh.line.color.rgb, sh.line.width = line, Pt(1.5)
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        return sh

    def card(self, s, x, y, w, h):
        return self.box(s, x, y, w, h, PANEL, alpha=82)

    def tag(self, s, txt, x, y):
        w = 0.3 + 0.13 * len(txt)
        b = self.box(s, x, y, w, 0.4, GOLD, radius=0.25)
        tf = b.text_frame
        tf.margin_left = tf.margin_right = Inches(0.12)
        tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = txt.upper()
        r.font.size, r.font.name = Pt(17), TITLE
        r.font.color.rgb = INK

    def pic(self, s, path, x, y, w, h):
        return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))

    def bar(self, s, x, y, w, h, value, color, track=PANEL2):
        self.box(s, x, y, w, h, track, radius=0.5, alpha=90)
        if value > 0:
            self.box(s, x, y, max(h, w * min(value, 1)), h, color, radius=0.5)

    def save(self, path):
        self.prs.save(path)


# =================================================================== le préshow
def build(df, ranks, out):
    D = Deck()
    role = df.position.mode()[0]
    R = ROLES.get(role, role)
    main = df[df.position == role]
    S, M, O = stats(df), stats(main), stats(main, "o_")
    champs = (df.groupby("champion").agg(n=("win", "size"), wr=("win", "mean"), k=("kills", "sum"),
                                         d=("deaths", "sum"), a=("assists", "sum"), dmg=("damage", "sum"),
                                         mins=("mins", "sum"), pos=("position", lambda p: p.mode()[0]))
              .assign(kda=lambda t: (t.k + t.a) / t.d.clip(lower=1), dpm=lambda t: t.dmg / t.mins)
              .sort_values("n", ascending=False))
    pool = champs[champs.pos == role].head(5)
    sig = pool.index[0]
    elig = champs[(champs.n >= 8) & (champs.pos == role)]
    best = elig.sort_values(["wr", "n"], ascending=False).index[0] if len(elig) else sig
    flex, solo = rank_txt(ranks.get("RANKED_FLEX_SR")), rank_txt(ranks.get("RANKED_SOLO_5x5"))
    five = rank_txt(ranks.get("RANKED_PREMADE_5x5"))
    # ligne des rangs : regroupe les files de même rang (ex. « Maître en Flex et en 5s »)
    by_rank = {}
    for (nm, _), q in ((flex, "Flex"), (five, "5s"), (solo, "solo/duo")):
        if nm != "Non classé":
            by_rank.setdefault(nm, []).append(q)
    rank_line = [f"{nm} en " + " et en ".join(qs) for nm, qs in by_rank.items()]
    QN = {420: "solo/duo", 440: "Flex", 710: "5s"}
    t0, t1 = df.date.iloc[0], df.date.iloc[-1]
    period = f"{MONTHS[t0.month - 1]} → {MONTHS[t1.month - 1]} {t1.year}"
    nq = df.queue_id.value_counts()

    # ---------- 1. Ouverture
    s = D.slide(sig, mode="left", strength=0.8)
    D.tag(s, "Préshow · Parties classées EUW", 0.8, 1.05)
    D.text(s, PLAYER, 0.75, 1.55, 9, 2.0, 150, WHITE, font_name=TITLE)
    D.text(s, TAG, 0.82, 3.6, 5, 0.8, 54, GOLD, font_name=TITLE)
    D.text(s, [[(rank_line[0], WHITE)] + [(f"   ·   {t}", MUTED) for t in rank_line[1:]]], 0.82, 4.55, 9.5, 0.5, 24,
           WHITE, bold=True)
    D.text(s, f"{S['games']} parties classées · {R} à {pct(len(main) / len(df))} · {period}",
           0.82, 5.1, 8, 0.4, 18, MUTED)
    D.text(s, f"Champion signature : {nice(sig)}", 0.82, 6.2, 6, 0.35, 15, GOLD, bold=True)

    # ---------- 2. Carte joueur
    s = D.slide(sig, "Le joueur à suivre", f"{nice(sig)} en main, la botlane en terrain de jeu" if role == "BOTTOM"
                else f"{nice(sig)} en main, {R} en terrain de jeu")
    D.pic(s, portrait(sig), 0.6, 1.95, 2.75, 5.0)
    cards = [("RANG FLEX", flex[0], flex[1]), ("RANG 5S", five[0], five[1]), ("RANG SOLO/DUO", solo[0], solo[1]),
             ("RECORD", f"{S['wins']}V – {S['games'] - S['wins']}D", f"{pct(S['wr'])} de victoires"),
             ("KDA", num(S["kda"], 2), f"{num(df.kills.mean(), 1)} / {num(df.deaths.mean(), 1)} / {num(df.assists.mean(), 1)}"),
             ("DÉGÂTS / MIN", num(S["dpm"]), f"{pct(S['dmg'])} des dégâts de l'équipe")]
    for i, (lab, val, sub) in enumerate(cards):
        x, y = 3.75 + (i % 3) * 3.07, 1.95 + (i // 3) * 2.55
        D.card(s, x, y, 2.85, 2.3)
        D.text(s, lab, x + 0.25, y + 0.22, 2.4, 0.3, 14, GOLD, bold=True)
        D.big(s, val, x + 0.25, y + 0.6, 2.5, 0.9, 40 if len(val) < 10 else 30, WHITE)
        D.text(s, sub, x + 0.25, y + 1.6, 2.4, 0.55, 14, MUTED)

    # ---------- 3. Champion pool
    s = D.slide(pool.index[min(2, len(pool) - 1)], "Le champion pool",
                f"{nice(pool.index[0])} en arme principale, {nice(best)} en arme fatale")
    for i, (ch, r) in enumerate(pool.iterrows()):
        x = 0.6 + i * 2.48
        D.pic(s, portrait(ch), x, 1.95, 2.28, 4.15)
        D.box(s, x, 4.75, 2.28, 1.35, INK, radius=0.1, alpha=78)
        col = GREEN if r.wr >= .5 else RED
        D.text(s, nice(ch).upper(), x + 0.15, 4.83, 2.0, 0.4, 24, WHITE, font_name=TITLE)
        D.big(s, pct(r.wr), x + 0.15, 5.2, 1.3, 0.55, 30, col)
        D.text(s, f"{int(r.n)} parties", x + 1.2, 5.32, 1.0, 0.3, 13, WHITE, align=PP_ALIGN.RIGHT)
        D.text(s, f"KDA {num(r.kda, 2)}", x + 1.2, 5.6, 1.0, 0.3, 13, MUTED, align=PP_ALIGN.RIGHT)
        D.bar(s, x, 6.2, 2.28, 0.1, r.wr, col)
    if best not in pool.index:
        rb = champs.loc[best]
        D.text(s, f"Hors top 5 : {nice(best)}, {pct(rb.wr)} de victoires sur {int(rb.n)} parties.",
               0.6, 6.5, 12, 0.35, 15, GOLD, bold=True)

    # ---------- 4. La stat qui tue
    duel = main.dropna(subset=["gd15"])
    ahead, behind = duel[duel.gd15 > 0], duel[duel.gd15 < 0]
    s = D.slide(sig, "La stat qui tue", mode="left", strength=0.9)
    D.big(s, pct(ahead.win.mean()), 0.6, 1.25, 7, 2.6, 190, GOLD)
    D.text(s, f"de victoires quand il sort de la phase de lane avec de l'or d'avance à 15 minutes",
           0.65, 4.1, 6.6, 1.1, 26, WHITE, bold=True)
    D.text(s, [[("Derrière à 15 min : ", MUTED), (pct(behind.win.mean()), RED)],
               [(f"En {R} : {len(ahead)} parties devant, {len(behind)} derrière · écart moyen ", MUTED),
                (f"{'+' if M['gd15'] > 0 else ''}{num(M['gd15'])} or", WHITE)]], 0.65, 5.3, 8.2, 1.0, 20, WHITE, bold=True, spacing=4)

    # ---------- 5. Le duel de la botlane
    rows = [("Or à 15 min", M["gold15"], O["gold15"], 0), ("CS à 15 min", M["cs15"], O["cs15"], 0),
            ("XP à 15 min", M["xp15"], O["xp15"], 0), ("KDA", M["kda"], O["kda"], 2),
            ("Dégâts / min", M["dpm"], O["dpm"], 0), ("Vision / min", M["vspm"], O["vspm"], 2)]
    won = sum(a > b for _, a, b, _ in rows)
    s = D.slide(pool.index[1] if len(pool) > 1 else sig,
                "Le duel de la botlane" if role == "BOTTOM" else f"Le duel au poste de {R}",
                (f"Devant ses adversaires directs sur les {len(rows)} indicateurs" if won == len(rows)
                 else f"Devant ses adversaires directs sur {won} indicateurs sur {len(rows)}"))
    D.text(s, PLAYER, 0.6, 2.0, 5, 0.5, 30, BLUE, font_name=TITLE)
    D.text(s, "SES ADVERSAIRES DIRECTS", 6.7, 2.0, 6.0, 0.5, 30, RED, font_name=TITLE, align=PP_ALIGN.RIGHT)
    cx, half, cap = 6.667, 1.9, 0.30
    for i, (lab, a, b, d) in enumerate(rows):
        y = 2.65 + i * 0.66
        rel = (a - b) / b if b else 0
        D.card(s, 0.6, y, 12.13, 0.56)
        D.big(s, num(a, d), 0.85, y + 0.02, 1.6, 0.5, 26, BLUE if a > b else WHITE)
        D.big(s, num(b, d), 10.9, y + 0.02, 1.6, 0.5, 26, RED if b > a else WHITE, align=PP_ALIGN.RIGHT)
        D.text(s, lab.upper(), 2.35, y + 0.14, 1.9, 0.3, 14, MUTED, bold=True)
        L = max(0.06, half * min(abs(rel), cap) / cap)
        D.box(s, cx - L if rel > 0 else cx, y + 0.19, L, 0.18, BLUE if rel > 0 else RED, radius=0.5)
        D.text(s, f"{'+' if rel > 0 else ''}{num(rel * 100)} %", (cx - L - 1.0) if rel > 0 else (cx + L + 0.1), y + 0.14, 0.9, 0.3, 14,
               BLUE if rel > 0 else RED, bold=True, align=PP_ALIGN.RIGHT if rel > 0 else PP_ALIGN.LEFT)
        ln = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(cx - 0.01), Inches(y + 0.08), Inches(0.02), Inches(0.4))
        ln.fill.solid()
        ln.fill.fore_color.rgb = MUTED
        ln.line.fill.background()
    D.text(s, f"Moyennes sur {len(main)} parties en {R}. Barre centrale : avance relative (pleine à 30 %), "
              "du côté du joueur qui mène.", 0.6, 6.68, 12.1, 0.3, 12, MUTED)

    # ---------- 6. Les matchups
    mu = (main.dropna(subset=["o_champion"]).groupby("o_champion").win.agg(["size", "mean"])
          .query("size >= 6").sort_values("mean", ascending=False))
    if len(mu) >= 4:
        worst = mu.index[-1]
        ww = int(round(mu.loc[worst, 'mean'] * mu.loc[worst, 'size']))
        s = D.slide(sig, "Les matchups",
                    f"{nice(worst)}, la bête noire : {ww} victoire{'s' if ww > 1 else ''} "
                    f"en {int(mu.loc[worst, 'size'])} duels")
        show = pd.concat([mu.head(4), mu.tail(4)]) if len(mu) >= 8 else mu
        D.text(s, "LES MEILLEURS", 0.6, 1.72, 5, 0.35, 20, GREEN, font_name=TITLE)
        D.text(s, "LES PIRES", 6.85, 1.72, 5, 0.35, 20, RED, font_name=TITLE)
        for i, (ch, r) in enumerate(show.iterrows()):
            col_x = 0.6 if i < 4 else 6.85
            y = 2.15 + (i % 4) * 1.12
            D.card(s, col_x, y, 5.9, 0.98)
            D.pic(s, round_icon(ch), col_x + 0.18, y + 0.14, 0.7, 0.7)
            D.text(s, nice(ch).upper(), col_x + 1.05, y + 0.12, 2.4, 0.4, 24, WHITE, font_name=TITLE)
            D.text(s, f"{int(r['size'])} duels", col_x + 1.05, y + 0.55, 2.0, 0.3, 13, MUTED)
            col = GREEN if r["mean"] >= .5 else RED
            D.bar(s, col_x + 3.0, y + 0.43, 1.75, 0.14, r["mean"], col)
            D.big(s, pct(r["mean"]), col_x + 4.85, y + 0.2, 0.95, 0.5, 26, col, align=PP_ALIGN.RIGHT)
        D.text(s, f"Taux de victoire de {PLAYER.title()} selon l'ADC adverse (au moins 6 duels)."
               if role == "BOTTOM" else "Taux de victoire selon l'adversaire direct (au moins 6 duels).",
               0.6, 6.68, 12, 0.3, 12, MUTED)

    # ---------- 7. Rôles
    roles = df.groupby("position").win.agg(["size", "mean"]).sort_values("size", ascending=False)
    off = df[df.position != role]
    if len(off) >= MIN_GAMES:
        weak = [p for p, r in roles.iterrows() if p != role and r["mean"] < M["wr"] - 0.1]
        wdf = df[df.position.isin(weak)]
        wnames = [ROLES.get(p, p).lower() for p in weak]
        wtxt = (", ".join(wnames[:-1]) + " et " + wnames[-1]) if len(wnames) > 1 else (wnames[0] if wnames else "")
        title = (f"{pct(M['wr'])} de victoires en {R}, {pct(wdf.win.mean())} en {wtxt}" if len(wdf) >= MIN_GAMES
                 else f"{pct(M['wr'])} de victoires en {R}, {pct(off.win.mean())} sur les autres postes")
        s = D.slide(sig, "Hors de sa zone", title)
        for i, (pos, r) in enumerate(roles.iterrows()):
            y = 2.1 + i * 0.9
            hot = pos == role
            D.card(s, 0.6, y, 8.0, 0.75)
            D.text(s, ROLES.get(pos, pos).upper(), 0.85, y + 0.13, 2.0, 0.5, 30, GOLD if hot else WHITE, font_name=TITLE)
            D.text(s, f"{int(r['size'])} parties", 2.7, y + 0.24, 1.4, 0.3, 14, MUTED)
            col = GREEN if r["mean"] >= .5 else RED
            D.bar(s, 4.1, y + 0.3, 3.0, 0.15, r["mean"], col)
            D.big(s, pct(r["mean"]), 7.2, y + 0.12, 1.25, 0.5, 28, col, align=PP_ALIGN.RIGHT)
        D.card(s, 9.0, 2.1, 3.73, 4.35)
        D.text(s, "À RETENIR", 9.3, 2.35, 3.2, 0.4, 24, GOLD, font_name=TITLE)
        lines = [f"{len(off)} parties hors {R}, soit {pct(len(off) / len(df))} du total."]
        if len(wdf) >= MIN_GAMES:
            lines.append(f"En {wtxt} : {pct(wdf.win.mean())} sur {len(wdf)} parties, "
                         f"{round((M['wr'] - wdf.win.mean()) * 100)} points sous son niveau en {R}.")
        good = [p for p, r in roles.iterrows() if p != role and p not in weak and r["size"] >= MIN_GAMES]
        for p in good:
            gap = round((roles.loc[p, "mean"] - M["wr"]) * 100)
            lines.append(f"En {ROLES.get(p, p).lower()} : {pct(roles.loc[p, 'mean'])} sur {int(roles.loc[p, 'size'])} parties, "
                         + (f"au même niveau qu'en {R}." if abs(gap) <= 5
                            else f"{abs(gap)} points {'au-dessus de' if gap > 0 else 'sous'} son niveau en {R}."))
        D.text(s, lines, 9.3, 2.9, 3.2, 3.4, 16, WHITE, spacing=10)

    # ---------- 8. Le facteur équipe
    grp = df.groupby("regulars").win.agg(["size", "mean"])
    grp = grp[grp["size"] >= MIN_GAMES]
    if len(grp) >= 3:
        topg = grp["mean"].idxmax()
        s = D.slide(pool.index[2] if len(pool) > 2 else sig, "Le facteur équipe",
                    f"Avec {topg} coéquipier{'s' if topg > 1 else ''} régulier{'s' if topg > 1 else ''} : "
                    f"{pct(grp.loc[topg, 'mean'])} de victoires")
        n = len(grp)
        wcol = 11.0 / n
        for i, (k, r) in enumerate(grp.iterrows()):
            x = 0.9 + i * wcol
            h = 3.4 * r["mean"] / max(grp["mean"].max(), .01)
            col = GOLD if k == topg else (GREEN if r["mean"] >= .5 else RED)
            D.box(s, x + 0.25, 5.85 - h, wcol - 0.5, h, col, radius=0.06)
            D.big(s, pct(r["mean"]), x, 5.85 - h - 0.6, wcol, 0.5, 30, WHITE, align=PP_ALIGN.CENTER)
            D.text(s, f"{k} régulier{'s' if k > 1 else ''}", x, 5.95, wcol, 0.35, 16, WHITE, bold=True,
                   align=PP_ALIGN.CENTER)
            D.text(s, f"{int(r['size'])} parties", x, 6.3, wcol, 0.3, 13, MUTED, align=PP_ALIGN.CENTER)
        per_q = " · ".join(f"{QN[q]} {pct(df[df.queue_id == q].win.mean())} ({nq[q]})" for q in (420, 440, 710) if nq.get(q))
        D.text(s, f"Coéquipier régulier : retrouvé dans son équipe sur au moins {REGULAR} parties (anonymisé). "
                  f"Victoires par file : {per_q}.",
               0.6, 6.68, 12.1, 0.3, 12, MUTED)

    # ---------- 9. Face à un pro
    if role == "BOTTOM":
        rows = [("KDA", M["kda"], PRO["kda"], 1, False), ("CS / min", M["csm"], PRO["csm"], 1, False),
                ("Dégâts / min", M["dpm"], PRO["dpm"], 0, False), ("Part des dégâts", M["dmg"], PRO["dmg"], 0, True),
                ("Participation aux kills", M["kp"], PRO["kp"], 0, True),
                ("Or d'avance à 15 min", M["gd15"], PRO["gd15"], 0, False),
                ("CS d'avance à 15 min", M["csd15"], PRO["csd15"], 1, False),
                ("Premier sang (participation)", M["fb"], PRO["fb"], 0, True)]
        better = sum(round(a, 3) > round(b, 3) for _, a, b, _, _ in rows)
        s = D.slide(sig, "Face à un pro", f"Contre {PRO['nom'].title()}, il fait mieux sur {better} stats sur {len(rows)}",
                    notes=f"Comparaison ludique : parties classées contre compétition professionnelle. Source pro : {PRO['source']}. "
                          f"À droite, son meilleur champion de 2026 : {nice(PRO['best'])}, meilleur taux de victoire "
                          "parmi ses champions joués au moins 10 fois.")
        D.pic(s, portrait(sig), 0.6, 1.95, 2.45, 4.1)
        D.text(s, PLAYER, 0.6, 6.1, 2.45, 0.4, 26, BLUE, font_name=TITLE, align=PP_ALIGN.CENTER)
        D.pic(s, portrait(PRO["best"]), 10.28, 1.95, 2.45, 4.1)
        D.box(s, 10.28, 4.72, 2.45, 1.33, INK, radius=0.1, alpha=80)
        D.text(s, "SON MEILLEUR CHAMPION", 10.43, 4.8, 2.2, 0.3, 11, GOLD, bold=True)
        D.text(s, nice(PRO["best"]).upper(), 10.43, 5.07, 2.2, 0.45, 26, WHITE, font_name=TITLE)
        D.text(s, f"{pct(PRO['best_wr'])} sur {PRO['best_n']} parties · KDA {num(PRO['best_kda'], 1)}",
               10.43, 5.55, 2.2, 0.3, 12, MUTED)
        D.text(s, f"{PRO['nom']} · KC", 10.28, 6.1, 2.45, 0.4, 26, RED, font_name=TITLE, align=PP_ALIGN.CENTER)
        for i, (lab, a, b, d, p) in enumerate(rows):
            y = 1.95 + i * 0.57
            fa = pct(a) if p else (f"{a:+.{d}f}" if "avance" in lab else num(a, d)).replace(".", ",")
            fb = pct(b) if p else (f"{b:+.{d}f}" if "avance" in lab else num(b, d)).replace(".", ",")
            win_a = round(a, 3) > round(b, 3)
            D.card(s, 3.3, y, 6.73, 0.5)
            D.big(s, fa, 3.5, y + 0.03, 1.4, 0.45, 24, GOLD if win_a else WHITE)
            D.text(s, lab, 4.9, y + 0.12, 3.6, 0.3, 15, MUTED, align=PP_ALIGN.CENTER)
            D.big(s, fb, 8.45, y + 0.03, 1.4, 0.45, 24, GOLD if b > a else WHITE, align=PP_ALIGN.RIGHT)
        D.text(s, f"En or : la meilleure valeur. Parties classées en {R} contre matchs pros. Source : {PRO['source']}.",
               0.6, 6.6, 12.1, 0.3, 12, MUTED)

    # ---------- 10. Ce qui fait la différence
    W_, L_ = stats(main[main.win == 1]), stats(main[main.win == 0])
    sg = lambda v, d=0: ("+" if v > 0 else "") + num(v, d)  # noqa: E731
    rows = [("Or d'avance à 15 min", sg(W_["gd15"]), sg(L_["gd15"])),
            ("CS d'avance à 15 min", sg(W_["csd15"], 1), sg(L_["csd15"], 1)),
            ("Morts par partie", num(W_["deaths"], 1), num(L_["deaths"], 1)),
            ("Dégâts / min", num(W_["dpm"]), num(L_["dpm"])),
            ("KDA", num(W_["kda"], 2), num(L_["kda"], 2))]
    s = D.slide(pool.index[3] if len(pool) > 3 else sig, "Ce qui fait la différence",
                f"{num(W_['gd15'] - L_['gd15'])} or d'écart à 15 min entre victoires et défaites")
    D.text(s, "VICTOIRES", 6.2, 1.95, 3.0, 0.5, 30, GREEN, font_name=TITLE, align=PP_ALIGN.CENTER)
    D.text(s, "DÉFAITES", 9.5, 1.95, 3.0, 0.5, 30, RED, font_name=TITLE, align=PP_ALIGN.CENTER)
    for i, (lab, a, b) in enumerate(rows):
        y = 2.6 + i * 0.8
        D.card(s, 0.6, y, 12.1, 0.68)
        D.text(s, lab, 0.9, y + 0.16, 5, 0.4, 20, WHITE, bold=True)
        D.big(s, a, 6.2, y + 0.06, 3.0, 0.55, 30, GREEN, align=PP_ALIGN.CENTER)
        D.big(s, b, 9.5, y + 0.06, 3.0, 0.55, 30, RED, align=PP_ALIGN.CENTER)
    D.text(s, f"Parties en {R} : {W_['games']} victoires, {L_['games']} défaites.", 0.6, 6.68, 12, 0.3, 12, MUTED)

    # ---------- 11. Mois par mois
    m = df.groupby([df.date.dt.year, df.date.dt.month]).win.agg(["size", "mean"])
    m = m[m["size"] >= MIN_GAMES]
    if len(m) >= 3:
        last = m.iloc[-1]
        lm = m.index[-1][1]
        s = D.slide(sig, "Mois par mois", f"{MONTHS_FULL[lm - 1]} : {pct(last['mean'])} de victoires sur "
                                          f"{int(last['size'])} parties")
        n = len(m)
        wcol = 12.1 / n
        for i, ((yy, mm), r) in enumerate(m.iterrows()):
            x = 0.6 + i * wcol
            h = 3.3 * r["mean"] / 0.75
            col = GOLD if i == n - 1 else (GREEN if r["mean"] >= .5 else RED)
            D.box(s, x + 0.3, 5.85 - h, wcol - 0.6, h, col, radius=0.06)
            D.big(s, pct(r["mean"]), x, 5.85 - h - 0.6, wcol, 0.5, 28, WHITE, align=PP_ALIGN.CENTER)
            D.text(s, MONTHS_FULL[mm - 1].upper(), x, 5.95, wcol, 0.4, 22, WHITE, font_name=TITLE, align=PP_ALIGN.CENTER)
            D.text(s, f"{int(r['size'])} parties", x, 6.32, wcol, 0.3, 13, MUTED, align=PP_ALIGN.CENTER)
        D.text(s, f"Taux de victoire mensuel (mois d'au moins {MIN_GAMES} parties). Vert : au-dessus de 50 %.",
               0.6, 6.68, 12, 0.3, 12, MUTED)

    # ---------- 12. Les clés
    keys = [("Gagner la lane", pct(ahead.win.mean()), "de victoires avec de l'or d'avance à 15 min."),
            ("Le pick de confiance", pct(champs.loc[best, "wr"]), f"de victoires sur {nice(best)} ({int(champs.loc[best, 'n'])} parties)."),
            ("Rester en {}".format(R) if len(off) >= MIN_GAMES else "Rester en vie",
             pct(M["wr"]) if len(off) >= MIN_GAMES else num(W_["deaths"], 1),
             f"de victoires en {R}, contre {pct(off.win.mean())} ailleurs." if len(off) >= MIN_GAMES
             else f"morts par victoire, contre {num(L_['deaths'], 1)} par défaite.")]
    s = D.slide(best, "Les clés de la prochaine game", "Trois chiffres à garder en tête avant de lancer la file")
    for i, (h, bigv, body) in enumerate(keys):
        x = 0.6 + i * 4.1
        D.card(s, x, 2.15, 3.85, 4.2)
        D.text(s, f"{i + 1} · {h.upper()}", x + 0.35, 2.4, 3.3, 0.5, 26, GOLD, font_name=TITLE)
        D.big(s, bigv, x + 0.35, 3.0, 3.3, 1.4, 88, WHITE)
        D.text(s, body, x + 0.35, 4.65, 3.2, 1.5, 18, MUTED)

    # ---------- 13. Coulisses
    s = D.slide(sig, "Dans les coulisses", "Comment ce préshow est fabriqué", strength=0.85)
    steps = [("API Riot", ["account-v1, league-v4", "match-v5 : détail et timeline", f"{S['games']} parties classées"]),
             ("SQLite", ["tables matches,", "participants (10 par partie),", "rank"]),
             ("SQL + pandas", ["adversaire direct par jointure,", "écarts à 15 min, matchups,", "coéquipiers réguliers"]),
             ("python-pptx", ["slides générées,", "titres écrits à partir des chiffres,", "images Data Dragon"])]
    for i, (h, body) in enumerate(steps):
        x = 0.6 + i * 3.15
        D.card(s, x, 2.3, 2.75, 3.0)
        D.big(s, str(i + 1), x + 0.3, 2.45, 0.8, 0.8, 44, GOLD)
        D.text(s, h.upper(), x + 0.3, 3.3, 2.3, 0.5, 30, WHITE, font_name=TITLE)
        D.text(s, body, x + 0.3, 3.9, 2.3, 1.3, 15, MUTED)
        if i < 3:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.83), Inches(3.6), Inches(0.26), Inches(0.38))
            a.fill.solid()
            a.fill.fore_color.rgb = GOLD
            a.line.fill.background()
    D.text(s, "Deux commandes pour tout mettre à jour : python riot_collect.py puis python preshow_build.py",
           0.6, 5.75, 12.1, 0.4, 17, WHITE, bold=True)

    # ---------- 14. Définitions et mentions
    s = D.slide(sig, "Dans les coulisses", "Les stats, définies", strength=0.88)
    defs = [("KDA", "(kills + assists) / morts, sur l'ensemble des parties"),
            ("DPM", "dégâts infligés aux champions par minute de jeu"),
            ("KP", "participation aux kills de l'équipe, moyenne par partie"),
            ("GD@15 / CSD@15", "écart d'or / de CS avec l'adversaire direct à 15:00 (timeline Riot)"),
            ("Adversaire direct", "joueur adverse au même poste (teamPosition)"),
            ("Coéquipier régulier", f"joueur retrouvé dans son équipe sur au moins {REGULAR} parties, anonymisé"),
            ("Échantillon", f"{S['games']} parties classées ({', '.join(f'{nq[q]} {QN[q]}' for q in (440, 710, 420) if nq.get(q))}), "
                            f"{period} ; commenté dès {MIN_GAMES} parties"),
            ("Référence pro", PRO["source"])]
    for i, (k, v) in enumerate(defs):
        y = 1.95 + i * 0.53
        D.card(s, 0.6, y, 12.1, 0.47)
        D.text(s, k, 0.85, y + 0.1, 2.9, 0.3, 15, GOLD, bold=True)
        D.text(s, v, 3.8, y + 0.1, 8.7, 0.3, 15, WHITE)
    D.text(s, "Projet de fan non officiel. Ce préshow n'est pas approuvé par Riot Games et ne reflète pas les opinions de "
              "Riot Games ni de quiconque participant officiellement à la production ou à la gestion de ses propriétés. "
              "Riot Games et toutes les propriétés associées sont des marques de Riot Games, Inc. Images : Data Dragon.",
           0.6, 6.25, 12.1, 0.7, 11, MUTED)

    D.save(out)
    print(f"{out} généré ({D.n} slides, {S['games']} parties).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="lol_games.db")
    ap.add_argument("--out", default="Preshow_Saffronyx.pptx")
    a = ap.parse_args()
    data, rk = load(a.db)
    build(data, rk, a.out)
