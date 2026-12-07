"""How complete are the injuries in API-Football compared with Transfermarkt? (README, "Comparing the two
injury sources")

For the players that are in both sources, it counts the muscle injuries per season in each source and how many of
the Transfermarkt ones the API also lists (start within 7 days). Needs app_data/api from the daily update.

    python3 compare_injury_sources.py
"""
import glob
import os

import pandas as pd

import api_bridge

D = "daten/transfermarkt_dcaribou/"
MUSCLE = r"muscle|muscular|hamstring|thigh|calf|groin|adductor|torn|strain|pulled|tear"
EXCL = r"cruciate|ligament|meniscus|ankle|knee|bone|fracture|concussion|ill|flu|corona|bruise"

games = pd.read_csv(D + "games.csv.gz", usecols=["game_id", "date", "competition_id"], parse_dates=["date"])
app = pd.read_csv(D + "appearances.csv.gz", usecols=["player_id", "player_club_id", "date", "minutes_played"],
                  parse_dates=["date"])
club_games = pd.read_csv(D + "club_games.csv.gz", usecols=["game_id", "club_id"])
names = pd.read_csv(D + "players.csv.gz", usecols=["player_id", "name", "date_of_birth"], parse_dates=["date_of_birth"])
tm = pd.read_csv(sorted(glob.glob("daten/verletzungen/player_injuries*.csv"), key=os.path.getmtime)[-1],
                 parse_dates=["from_date"])
fx, pm, opt = api_bridge.read_api()
pmap = api_bridge.map_players(pm, app, names, api_bridge.map_clubs(fx, games, club_games), opt["squads"])
sd = opt["sidelined"].assign(start=lambda d: pd.to_datetime(d.start, errors="coerce"))

both = [a for a in set(sd.player_id) if a in pmap]
to_api = {pmap[a]: a for a in both}
tm = tm[tm.player_id.isin(to_api)].assign(api=lambda d: d.player_id.map(to_api))
sd = sd[sd.player_id.isin(both)]


def muscle(text):
    t = text.str.lower()
    return t.str.contains(MUSCLE, na=False) & ~t.str.contains(EXCL, na=False)


rows = []
for s in range(2017, 2026):
    lo, hi = pd.Timestamp(f"{s}-07-01"), pd.Timestamp(f"{s + 1}-06-30")
    t = tm[tm.from_date.between(lo, hi) & muscle(tm.injury_reason)]
    a = sd[sd.start.between(lo, hi) & muscle(sd.type)]
    m = t.merge(a, left_on="api", right_on="player_id", suffixes=("", "_api"))
    found = m[(m.start - m.from_date).abs().dt.days <= 7].drop_duplicates(["api", "from_date"])
    rows.append(dict(season=f"{s}/{(s + 1) % 100:02d}", transfermarkt=len(t), api_football=len(a), in_both=len(found)))
print(f"{len(both)} players in both sources")
print(pd.DataFrame(rows).to_string(index=False))
