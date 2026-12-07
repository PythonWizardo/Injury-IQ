"""Live data for the running season: fixtures and results from OpenLigaDB (free, open community API, no key).

Writes app_data/live_fixtures.csv with every Bundesliga and DFB-Pokal match of the current season (played and
upcoming). The dashboard uses it for the tab "This week (live)": current matchday, the club's fixtures in the last and
next 14 days, recent results. Run it before every matchday (the GitHub Action in .github/workflows does it weekly).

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
for league, comp in [("bl1", "Bundesliga"), ("dfb", "DFB-Pokal")]:
    with urllib.request.urlopen(f"https://api.openligadb.de/getmatchdata/{league}/{season}", timeout=60) as r:
        data = json.load(r)
    for m in data:
        res = [x for x in m.get("matchResults") or [] if x.get("resultTypeID") == 2] or (m.get("matchResults") or [None])
        res = res[-1] if res else None
        for side, other, home in [("team1", "team2", True), ("team2", "team1", False)]:
            name = m[side]["teamName"]
            rows.append(dict(date=m["matchDateTime"][:10], competition=comp, matchday=m["group"]["groupOrderID"],
                             team=name, club=CLUBS.get(name) or name, opponent=m[other]["teamName"], home=home,
                             finished=m["matchIsFinished"],
                             goals_for=(res["pointsTeam1"] if home else res["pointsTeam2"]) if res and m["matchIsFinished"] else None,
                             goals_against=(res["pointsTeam2"] if home else res["pointsTeam1"]) if res and m["matchIsFinished"] else None))
df = pd.DataFrame(rows).sort_values(["date", "competition"])
df["season"] = season
df.to_csv("app_data/live_fixtures.csv", index=False)
bl = df[df.competition == "Bundesliga"]
played = bl[bl.finished]
print(f"Season {season}/{(season + 1) % 100:02d}: {played.matchday.max()} matchdays played (last game {played.date.max()}), "
      f"next game {bl[~bl.finished].date.min()}; {len(df) // 2} matches saved to app_data/live_fixtures.csv")
