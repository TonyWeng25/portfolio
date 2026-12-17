# Préshow LoL — Saffronyx#BANG

Un préshow façon OTP construit sur mes **vraies parties classées EUW** (232 parties, juin → décembre 2026 : Flex, 5s et solo/duo), récupérées via l'API Riot.

## Contenu

| Fichier | Rôle |
|---|---|
| `Preshow_Saffronyx.pdf` | Le préshow (14 slides : 12 « plateau » + 2 « coulisses ») |
| `riot_collect.py` | Collecte API Riot (files 420 solo/duo, 440 Flex, 710 5s) → SQLite (account-v1, league-v4, match-v5 + timeline) et images Data Dragon |
| `riot_collect_schema.py` | Schéma SQLite : `matches`, `participants` (10 lignes par partie, stats à 15 min), `rank` |
| `preshow_build.py` | Analyse (SQL + pandas) et génération du PowerPoint avec python-pptx |

## Ce que le préshow analyse

1. Carte d'identité : rangs Flex, 5s et solo/duo, record, KDA, dégâts par minute
2. Champion pool sur le poste principal
3. Taux de victoire avec / sans avance d'or à 15 min
4. Duel de botlane contre l'adversaire direct (or, CS, XP à 15 min, KDA, DPM, vision)
5. Matchups : meilleurs et pires ADC adverses
6. Performance par poste
7. Effet des coéquipiers réguliers (anonymisés)
8. Comparaison avec un ADC pro (Caliste, données gol.gg) et son meilleur champion de 2026
9. Victoires vs défaites : ce qui change
10. Évolution mois par mois
11. Trois chiffres clés, puis le pipeline et les définitions

La base SQLite n'est pas publiée ici : elle contient les identifiants Riot des autres joueurs de chaque partie. `riot_collect.py` la recrée, images comprises.

## Relancer avec ses propres données

```bash
pip install requests pandas python-pptx pillow
export RIOT_API_KEY="RGAPI-..."          # Windows PowerShell : $env:RIOT_API_KEY="RGAPI-..."
python riot_collect.py                   # met à jour lol_games.db et assets_lol/
python preshow_build.py                  # régénère Preshow_Saffronyx.pptx
```

La clé de développement Riot expire au bout de 24 h : elle se passe uniquement par variable d'environnement, jamais dans le code.

## Polices

Titres en Bebas Neue, texte en Barlow et chiffres en Barlow Condensed (licence OFL, Google Fonts). Le PDF les embarque ; pour régénérer le `.pptx`, installez-les d'abord.

---|---|
| `Preshow_Saffronyx.pdf` | Le préshow (14 slides : 12 « plateau » + 2 « coulisses ») |
| `riot_collect.py` | Collecte API Riot (files 420 solo/duo, 440 Flex, 710 5s) → SQLite (account-v1, league-v4, match-v5 + timeline) et images Data Dragon |
| `riot_collect_schema.py` | Schéma SQLite : `matches`, `participants` (10 lignes par partie, stats à 15 min), `rank` |
| `preshow_build.py` | Analyse (SQL + pandas) et génération du PowerPoint avec python-pptx |

## Ce que le préshow analyse

1. Carte d'identité : rangs Flex, 5s et solo/duo, record, KDA, dégâts par minute
2. Champion pool sur le poste principal
3. Taux de victoire avec / sans avance d'or à 15 min
4. Duel de botlane contre l'adversaire direct (or, CS, XP à 15 min, KDA, DPM, vision)
5. Matchups : meilleurs et pires ADC adverses
6. Performance par poste
7. Effet des coéquipiers réguliers (anonymisés)
8. Comparaison avec un ADC pro (Caliste, données gol.gg) et son meilleur champion de 2026
9. Victoires vs défaites : ce qui change
10. Évolution mois par mois
11. Trois chiffres clés, puis le pipeline et les définitions

La base SQLite n'est pas publiée ici : elle contient les identifiants Riot des autres joueurs de chaque partie. `riot_collect.py` la recrée, images comprises.

## Relancer avec ses propres données

```bash
pip install requests pandas python-pptx pillow
export RIOT_API_KEY="RGAPI-..."          # Windows PowerShell : $env:RIOT_API_KEY="RGAPI-..."
python riot_collect.py                   # met à jour lol_games.db et assets_lol/
python preshow_build.py                  # régénère Preshow_Saffronyx.pptx
```

La clé de développement Riot expire au bout de 24 h : elle se passe uniquement par variable d'environnement, jamais dans le code.

## Polices

Le PDF embarque les polices. Pour que le `.pptx` s'affiche comme prévu dans PowerPoint, installez les fichiers du dossier `fonts/` (double-clic → Installer) avant d'ouvrir la présentation.

---
Projet de fan non officiel. Ce préshow n'est pas approuvé par Riot Games et ne reflète pas les opinions de Riot Games ni de quiconque participant officiellement à la production ou à la gestion de ses propriétés. Riot Games et toutes les propriétés associées sont des marques de Riot Games, Inc.
