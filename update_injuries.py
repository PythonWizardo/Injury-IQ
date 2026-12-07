"""Daily API-Football step: who is out this matchday, then all other API data (api_football.py).

The list of absences comes from the /injuries endpoint: the players each club is expected to miss in its next
Bundesliga match, injured, ill or suspended ("Missing Fixture" = out, "Questionable" = doubtful). These reports
come out a few days before a match; until then we show who missed the club's last match.

Needs the key in API_FOOTBALL_KEY (GitHub: repository secret). Without a key, or if the API fails, the last list
stays. Writes app_data/unavailable_api.csv: club, player, status, reason, fixture_date, source, as_of
"""
import datetime as dt
import os
import sys
import unicodedata
from difflib import get_close_matches

import pandas as pd

import api_football

LEAGUE = 78  # Bundesliga
OUT = "app_data/unavailable_api.csv"

# API-Football team names -> the club names in our data and in the app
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
    """API-Football often shortens first names ("H. Kane"); use the name we have for that player if we can."""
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


def roster_names():
    """Player names per club from the last two seasons of our data."""
    try:
        w = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    except OSError:
        return {}
    last = w.sort_values("week").groupby("player_id").tail(1)
    last = last[last.season >= last.season.max() - 1]
    return last.groupby("club")["name"].apply(list).to_dict()


def entry(it, date):
    return dict(team=it["team"]["name"], player=it["player"]["name"], type=it["player"].get("type") or "",
                reason=it["player"].get("reason") or "", fixture_date=date)


def main(fetch=api_football.get):
    if not os.environ.get("API_FOOTBALL_KEY", "").strip():
        print("API_FOOTBALL_KEY not set: list of absences not refreshed")
        return
    today = dt.date.today()
    season = api_football.season_now(today)
    try:
        fixtures = fetch("fixtures", league=LEAGUE, season=season, next=9)
        rows = [entry(it, f["fixture"]["date"][:10]) for f in fixtures
                for it in fetch("injuries", fixture=f["fixture"]["id"])]
        if fixtures and not rows:  # no reports for the next match yet: each club's last match instead
            entries = fetch("injuries", league=LEAGUE, season=season)
            last = {}
            for it in entries:
                d = it["fixture"]["date"][:10]
                if d <= today.isoformat():
                    last[it["team"]["name"]] = max(last.get(it["team"]["name"], ""), d)
            rows = [entry(it, it["fixture"]["date"][:10]) for it in entries
                    if last.get(it["team"]["name"]) == it["fixture"]["date"][:10]]
            print(f"no reports for the next match yet: {len(rows)} players missed their club's last match")
    except Exception as e:  # keep yesterday's list
        print("API-Football request failed, list not refreshed:", e)
        return
    if not fixtures:
        print("no upcoming Bundesliga fixtures (winter or summer break?): list not refreshed")
        return
    names = roster_names()
    out = pd.DataFrame(rows, columns=["team", "player", "type", "reason", "fixture_date"])
    out["club"] = out.team.map(club_of)
    out["player"] = [full_name(p, names.get(c, [])) for p, c in zip(out.player, out.club)]
    out["status"] = out.type.map(lambda t: "Doubtful" if "question" in t.lower() else "Out")
    out["source"], out["as_of"] = "API-Football", today.isoformat()
    out = out.drop_duplicates(["club", "player"])[["club", "player", "status", "reason", "fixture_date", "source", "as_of"]]
    os.makedirs("app_data", exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"{len(out)} players listed for {out.club.nunique()} clubs -> {OUT}")


if __name__ == "__main__":
    main()
    try:
        api_football.run()
    except Exception as e:  # the daily update must go on
        print("API-Football data update incomplete:", type(e).__name__, e)
    sys.exit(0)
