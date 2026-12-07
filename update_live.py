"""Live data for the running season from OpenLigaDB (free, open community API, no key):

  * app_data/live_fixtures.csv: every match of the current season of the Bundesliga clubs in the Bundesliga,
    DFB-Pokal, Champions League, Europa League and Conference League (played and upcoming)
  * app_data/live_national.csv: national-team matches (Nations League, Germany's internationals) = the calendar of
    international windows and which national teams played

The dashboard uses them in the tab "This week (live)". The GitHub Action in .github/workflows runs this every day.

Usage:  python3 update_live.py
"""
import datetime as dt
import json
import urllib.request

import pandas as pd

# OpenLigaDB team names -> club names used in our Transfermarkt data (None = club not in our data yet)
CLUBS = {
    "FC Bayern München": "Bayern Munich", "Borussia Dortmund": "Borussia Dortmund", "Bayer 04 Leverkusen": "Bayer 04 Leverkusen",
    "RB Leipzig": "RB Leipzig", "VfB Stuttgart": "VfB Stuttgart", "Eintracht Frankfurt": "Eintracht Frankfurt",
    "SC Freiburg": "SC Freiburg", "TSG Hoffenheim": "TSG 1899 Hoffenheim", "SV Werder Bremen": "SV Werder Bremen",
    "Borussia Mönchengladbach": "Borussia Mönchengladbach", "1. FC Union Berlin": "1.FC Union Berlin",
    "FC Augsburg": "FC Augsburg", "1. FSV Mainz 05": "1.FSV Mainz 05", "1. FC Köln": "1.FC Köln", "Hamburger SV": "Hamburger SV",
    "FC Schalke 04": "FC Schalke 04", "SC Paderborn 07": "SC Paderborn 07", "VfL Wolfsburg": "VfL Wolfsburg",
    "1. FC Heidenheim 1846": "1. Fußballclub Heidenheim 1846", "FC St. Pauli": "FC St. Pauli", "VfL Bochum": "VfL Bochum",
    "Holstein Kiel": "Holstein Kiel", "SV Darmstadt 98": "SV Darmstadt 98", "SV 07 Elversberg": None,
}

today = dt.date.today()
season = today.year if today.month >= 7 else today.year - 1
rows = []
CLUB_COMPS = [("bl1", "Bundesliga"), ("dfb", "DFB-Pokal"), ("ucl", "Champions League"), ("uel2026", "Europa League"),
              ("uecl2026", "Conference League")]
NATIONAL_COMPS = [("nla", "Nations League"), ("DFBN", "Germany internationals")]


def get(league):
    try:
        with urllib.request.urlopen(f"https://api.openligadb.de/getmatchdata/{league}/{season}", timeout=60) as r:
            return json.load(r)
    except Exception as e:  # a competition missing for a season must not stop the update
        print("skipped", league, type(e).__name__)
        return []


bl_clubs = {m[s]["teamName"] for m in get("bl1") for s in ("team1", "team2")}
for league, comp in CLUB_COMPS:
    data = get(league)
    for m in data:
        res = [x for x in m.get("matchResults") or [] if x.get("resultTypeID") == 2] or (m.get("matchResults") or [None])
        res = res[-1] if res else None
        for side, other, home in [("team1", "team2", True), ("team2", "team1", False)]:
            name = m[side]["teamName"]
            if name not in bl_clubs:
                continue
            rows.append(dict(date=m["matchDateTime"][:10], competition=comp, matchday=m["group"]["groupOrderID"],
                             team=name, club=CLUBS.get(name) or name, opponent=m[other]["teamName"], home=home,
                             finished=m["matchIsFinished"],
                             goals_for=(res["pointsTeam1"] if home else res["pointsTeam2"]) if res and m["matchIsFinished"] else None,
                             goals_against=(res["pointsTeam2"] if home else res["pointsTeam1"]) if res and m["matchIsFinished"] else None))
df = pd.DataFrame(rows).drop_duplicates(["date", "team", "opponent"]).sort_values(["date", "competition"])
df["season"] = season
df.to_csv("app_data/live_fixtures.csv", index=False)

# national teams: OpenLigaDB uses German country names -> English names as in the Transfermarkt data
COUNTRY = {"Deutschland": "Germany", "Niederlande": "Netherlands", "Belgien": "Belgium", "Dänemark": "Denmark",
           "England": "England", "Frankreich": "France", "Griechenland": "Greece", "Italien": "Italy", "Kroatien": "Croatia",
           "Norwegen": "Norway", "Portugal": "Portugal", "Serbien": "Serbia", "Spanien": "Spain", "Tschechien": "Czech Republic",
           "Türkei": "Turkey", "Wales": "Wales", "Österreich": "Austria", "Schweiz": "Switzerland", "Polen": "Poland",
           "Schweden": "Sweden", "Ungarn": "Hungary", "Schottland": "Scotland", "Ukraine": "Ukraine", "Slowenien": "Slovenia",
           "Slowakei": "Slovakia", "Rumänien": "Romania", "Bosnien-Herzegowina": "Bosnia-Herzegovina", "Island": "Iceland",
           "Irland": "Ireland", "Nordirland": "Northern Ireland", "Finnland": "Finland", "Albanien": "Albania", "Georgien": "Georgia"}
nat = []
for league, comp in NATIONAL_COMPS:
    for m in get(league):
        for side, other in [("team1", "team2"), ("team2", "team1")]:
            name = m[side]["teamName"]
            nat.append(dict(date=m["matchDateTime"][:10], competition=comp, team=name, country=COUNTRY.get(name, name),
                            opponent=m[other]["teamName"], finished=m["matchIsFinished"]))
nd = pd.DataFrame(nat).drop_duplicates(["date", "team", "opponent"]).sort_values("date") if nat else pd.DataFrame(
    columns=["date", "competition", "team", "country", "opponent", "finished"])
nd.to_csv("app_data/live_national.csv", index=False)
bl = df[df.competition == "Bundesliga"]
played = bl[bl.finished]
print(f"Season {season}/{(season + 1) % 100:02d}: {played.matchday.max()} matchdays played (last game {played.date.max()}), "
      f"next game {bl[~bl.finished].date.min()}; {len(df)} club-match rows (all competitions) and "
      f"{len(nd)} national-team rows saved")
