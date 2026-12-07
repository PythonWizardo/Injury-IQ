"""Current injuries and suspensions of all Bundesliga clubs (API-Football), refreshed by the daily update.

Source: API-Football (api-sports.io), endpoint /injuries: the players each club is expected to miss
in its next Bundesliga match (injured, ill or suspended), "Missing Fixture" = out, "Questionable" = doubtful.
Until the reports for the next match are published (a few days before it), the list shows who missed the
club's last match.
Then runs api_football.py for all other API-Football data.

Needs an API key in the environment variable API_FOOTBALL_KEY (in GitHub: repository secret
API_FOOTBALL_KEY). Without a key, or if the API answers with an error, the last list is kept.

Writes app_data/unavailable_api.csv: club, player, status, reason, fixture_date, source, as_of
"""
import datetime as dt
import json
import os
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from difflib import get_close_matches

import pandas as pd

BASE = "https://v3.football.api-sports.io"
LEAGUE = 78  # Bundesliga
OUT = "app_data/unavailable_api.csv"

# API-Football team names -> club names used in our data (and in the app)
TEAMS = {
    "Bayern München": "Bayern Munich", "Bayern Munich": "Bayern Munich", "Borussia Dortmund": "Borussia Dortmund",
    "Bayer Leverkusen": "Bayer 04 Leverkusen", "RB Leipzig": "RB Leipzig", "VfB Stuttgart": "VfB Stuttgart",
    "Eintracht Frankfurt": "Eintracht Frankfurt", "SC Freiburg": "SC Freiburg", "1899 Hoffenheim": "TSG 1899 Hoffenheim",
    "Werder Bremen": "SV Werder Bremen", "Borussia Mönchengladbach": "Borussia Mönchengladbach",
    "Union Berlin": "1.FC Union Berlin", "FC Augsburg": "FC Augsburg", "FSV Mainz 05": "1.FSV Mainz 05",
    "1. FC Köln": "1.FC Köln", "1.FC Köln": "1.FC Köln", "Hamburger SV": "Hamburger SV", "FC Schalke 04": "FC Schalke 04",
    "SC Paderborn 07": "SC Paderborn 07", "Paderborn": "SC Paderborn 07", "VfL Wolfsburg": "VfL Wolfsburg",
    "1. FC Heidenheim": "1. Fußballclub Heidenheim 1846", "FC Heidenheim": "1. Fußballclub Heidenheim 1846",
    "FC St. Pauli": "FC St. Pauli", "VfL Bochum": "VfL Bochum", "Holstein Kiel": "Holstein Kiel",
    "SV Darmstadt 98": "SV Darmstadt 98", "SV Elversberg": "SV 07 Elversberg",
}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace("-", " ").replace(".", ". ").split())


def club_of(team):
    if team in TEAMS:
        return TEAMS[team]
    hit = get_close_matches(norm(team), [norm(k) for k in TEAMS], n=1, cutoff=0.75)
    return next((v for k, v in TEAMS.items() if hit and norm(k) == hit[0]), team)


def full_name(api_name, candidates):
    """API-Football often abbreviates first names ("H. Kane"); map to the name we use for the player."""
    a = norm(api_name).split()
    if not a or not candidates:
        return api_name
    exact = [c for c in candidates if norm(c) == " ".join(a)]
    if exact:
        return exact[0]
    initial = a[0][0] if len(a) > 1 and a[0].endswith(".") else None
    surname = " ".join(a[1:]) if initial else " ".join(a)
    same = [c for c in candidates if norm(c).endswith(" " + surname) or norm(c) == surname]
    if initial:
        same = [c for c in same if norm(c)[0] == initial] or same
    if len(same) == 1:
        return same[0]
    close = get_close_matches(norm(api_name), {norm(c): c for c in candidates}, n=1, cutoff=0.85)
    return {norm(c): c for c in candidates}[close[0]] if close else api_name


def get(path, key, **params):
    req = urllib.request.Request(f"{BASE}/{path}?{urllib.parse.urlencode(params)}", headers={"x-apisports-key": key})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.load(r)
    if data.get("errors"):
        raise RuntimeError(data["errors"])
    return data.get("response", [])


def roster_names():
    """Names of the players we know per club (last season's squads, moved by summer transfers)."""
    try:
        w = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    except OSError:
        return {}
    last = w.sort_values("week").groupby("player_id").tail(1)
    last = last[last.season >= last.season.max() - 1]
    return last.groupby("club")["name"].apply(list).to_dict()


def main(fetch=get):
    key = os.environ.get("API_FOOTBALL_KEY", "").strip()
    if not key:
        print("API_FOOTBALL_KEY not set: injury list not refreshed (app keeps the last list).")
        return 0
    today = dt.date.today()
    season = today.year if today.month >= 7 else today.year - 1
    try:
        fixtures = fetch("fixtures", key, league=LEAGUE, season=season, next=9)
        rows = []
        for f in fixtures:
            for it in fetch("injuries", key, fixture=f["fixture"]["id"]):
                rows.append(dict(team=it["team"]["name"], player=it["player"]["name"],
                                 type=it["player"].get("type") or "", reason=it["player"].get("reason") or "",
                                 fixture_date=f["fixture"]["date"][:10]))
    except Exception as e:  # keep the last list if the API fails
        print("API-Football request failed, injury list not refreshed:", e)
        return 0
    if not fixtures:
        print("No upcoming Bundesliga fixtures returned (winter/summer break?): list not refreshed.")
        return 0
    if not rows:  # reports for the next match appear only a few days before it: use each club's last match
        try:
            entries = fetch("injuries", key, league=LEAGUE, season=season)
        except Exception as e:
            print("season injury list failed:", e)
            entries = []
        last = {}
        for it in entries:
            d = it["fixture"]["date"][:10]
            if d <= today.isoformat():
                last[it["team"]["name"]] = max(last.get(it["team"]["name"], ""), d)
        for it in entries:
            d = it["fixture"]["date"][:10]
            if last.get(it["team"]["name"]) == d:
                rows.append(dict(team=it["team"]["name"], player=it["player"]["name"],
                                 type=it["player"].get("type") or "", reason=it["player"].get("reason") or "",
                                 fixture_date=d))
        print(f"no reports for the next match yet: {len(rows)} players who missed their club's last match")
    names = roster_names()
    out = pd.DataFrame(rows, columns=["team", "player", "type", "reason", "fixture_date"])
    out["club"] = out.team.map(club_of)
    out["player"] = [full_name(p, names.get(c, [])) for p, c in zip(out.player, out.club)]
    out["status"] = out.type.map(lambda t: "Doubtful" if "question" in t.lower() else "Out")
    out["source"] = "API-Football"
    out["as_of"] = today.isoformat()
    out = out.drop_duplicates(["club", "player"])[["club", "player", "status", "reason", "fixture_date", "source", "as_of"]]
    os.makedirs("app_data", exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} players listed for {out.club.nunique()} clubs ({len(fixtures)} upcoming fixtures) -> {OUT}")
    return 0


if __name__ == "__main__":
    main()
    try:  # all further API-Football data (minutes, squads, injury periods, match statistics), see api_football.py
        import api_football
        api_football.run()
    except Exception as e:  # never stop the daily update
        print("API-Football data update incomplete:", type(e).__name__, e)
    sys.exit(0)
