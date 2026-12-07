"""API-Football (api-sports.io): everything InjuryIQ uses from it, fetched by the daily update.

Writes app_data/api/ (committed by the GitHub Action, so the app and the next run can use it):
  fixtures_<season>.csv            Bundesliga (and, for the running season, DFB-Pokal and European cup) fixtures
  player_matches_<season>.csv.gz   one row per player and match: minutes, substitute, position, rating, duels,
                                   dribbles, fouls, tackles, cards (fetched once per finished match, then cached)
  squads.csv                       current squads of the Bundesliga clubs (incl. new signings)
  coaches.csv                      coaches per club with start and end (coach changes)
  injuries_season.csv              every "missing / doubtful" entry of the running season (per fixture)
  sidelined.csv                    injury and absence periods per player (type, start, end)
  ../unavailable_api.csv           who misses the next Bundesliga match (shown in the app)

Budget: the first run needs roughly 3,500 requests (back-fill of seasons 2017-2025), later runs ~100 per day.
Pro plan: 7,500 requests per day, 300 per minute. Without a key nothing happens.
"""
import datetime as dt
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

BASE = "https://v3.football.api-sports.io"
DIR = "app_data/api"
BUNDESLIGA = 78
CUPS = {81: "DFB-Pokal", 2: "Champions League", 3: "Europa League", 848: "Conference League"}
HISTORY = range(2017, 2026)          # seasons back-filled for the new match-statistics features
TIME_BUDGET = 30 * 60                # seconds; the rest of the back-fill continues on the next run
T0 = time.time()
_lock = threading.Lock()
_last = [0.0]
used = [0]


class ApiError(RuntimeError):
    pass


def get(path, **params):
    key = os.environ["API_FOOTBALL_KEY"].strip()
    url = f"{BASE}/{path}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        with _lock:  # stay below 300 requests per minute
            wait = _last[0] + 0.21 - time.time()
            if wait > 0:
                time.sleep(wait)
            _last[0] = time.time()
            used[0] += 1
        try:
            req = urllib.request.Request(url, headers={"x-apisports-key": key, "User-Agent": "InjuryIQ"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
        except Exception as e:  # network hiccup: retry
            if attempt == 3:
                raise ApiError(f"{path}: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        err = data.get("errors")
        if err and ("rateLimit" in str(err) or "requests" in str(err).lower() and "minute" in str(err).lower()):
            time.sleep(10)
            continue
        if err:
            raise ApiError(f"{path} {params}: {err}")
        out = data.get("response", [])
        pg = data.get("paging") or {}
        if pg.get("total", 1) > pg.get("current", 1) and "page" not in params:
            for p in range(2, pg["total"] + 1):
                out += get(path, page=p, **params)
        return out
    raise ApiError(f"{path}: rate limit")


def season_now(today=None):
    today = today or dt.date.today()
    return today.year if today.month >= 7 else today.year - 1


FX_COLS = ["fixture_id", "date", "league_id", "competition", "round", "status", "home_id", "home", "away_id", "away",
           "goals_home", "goals_away"]


def fixtures(league, season):
    rows = []
    for f in get("fixtures", league=league, season=season):
        rows.append(dict(fixture_id=f["fixture"]["id"], date=f["fixture"]["date"][:10], league_id=league,
                         competition=f["league"]["name"], round=f["league"].get("round"),
                         status=f["fixture"]["status"]["short"],
                         home_id=f["teams"]["home"]["id"], home=f["teams"]["home"]["name"],
                         away_id=f["teams"]["away"]["id"], away=f["teams"]["away"]["name"],
                         goals_home=f["goals"]["home"], goals_away=f["goals"]["away"]))
    return pd.DataFrame(rows, columns=FX_COLS)


def n(x):
    return None if x in (None, "", "-") else x


def match_players(fid):
    rows = []
    for t in get("fixtures/players", fixture=fid):
        for p in t.get("players", []):
            s = (p.get("statistics") or [{}])[0]
            g, du, dr, fo, ta, ca = (s.get(k) or {} for k in ("games", "duels", "dribbles", "fouls", "tackles", "cards"))
            rows.append(dict(fixture_id=fid, team_id=t["team"]["id"], team=t["team"]["name"],
                             player_id=p["player"]["id"], name=p["player"]["name"],
                             minutes=n(g.get("minutes")), substitute=g.get("substitute"), position=g.get("position"),
                             rating=n(g.get("rating")), duels=n(du.get("total")), duels_won=n(du.get("won")),
                             dribbles=n(dr.get("attempts")), fouls_drawn=n(fo.get("drawn")),
                             fouls_committed=n(fo.get("committed")), tackles=n(ta.get("total")),
                             yellow=n(ca.get("yellow")), red=n(ca.get("red"))))
    return rows


def update_player_matches(season, fx, bl_teams):
    """Fetch player statistics for finished matches that are not cached yet."""
    path = f"{DIR}/player_matches_{season}.csv.gz"
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["fixture_id"])
    done = set(old.fixture_id)
    todo = fx[fx.status.isin(["FT", "AET", "PEN"]) & ~fx.fixture_id.isin(done)
              & (fx.home_id.isin(bl_teams) | fx.away_id.isin(bl_teams))].fixture_id.tolist()
    new = []
    with ThreadPoolExecutor(4) as ex:
        for chunk_start in range(0, len(todo), 40):
            if time.time() - T0 > TIME_BUDGET:
                print(f"  time budget reached, {len(todo) - chunk_start} matches of {season} left for the next run")
                break
            for rows in ex.map(match_players, todo[chunk_start:chunk_start + 40]):
                new += rows
    if new:
        out = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
        out.to_csv(path, index=False)
    print(f"  {season}: {len(set(pd.DataFrame(new).fixture_id)) if new else 0} new matches, "
          f"{len(done) + (len(set(pd.DataFrame(new).fixture_id)) if new else 0)} cached")


def sidelined(player_ids):
    rows = []
    ids = list(player_ids)
    batched = True
    for i in range(0, len(ids), 20):
        part = ids[i:i + 20]
        try:
            res = get("sidelined", players="-".join(map(str, part))) if batched else None
        except ApiError:
            batched, res = False, None
        if res is None:  # older API versions: one player per request
            res = []
            for pid in part:
                for s in get("sidelined", player=pid):
                    s["_pid"] = pid
                    res.append(s)
        for it in res:
            if "sidelined" in it:  # batched answer: one item per player
                pid = it.get("id") or (it.get("player") or {}).get("id")
                for s in it["sidelined"]:
                    rows.append(dict(player_id=pid, type=s.get("type"), start=s.get("start"), end=s.get("end")))
            else:
                rows.append(dict(player_id=it.get("_pid", part[0]), type=it.get("type"), start=it.get("start"),
                                 end=it.get("end")))
        if time.time() - T0 > TIME_BUDGET + 600:
            break
    return pd.DataFrame(rows, columns=["player_id", "type", "start", "end"])


def run():
    if not os.environ.get("API_FOOTBALL_KEY", "").strip():
        print("API_FOOTBALL_KEY not set: API-Football data not refreshed.")
        return
    os.makedirs(DIR, exist_ok=True)
    season = season_now()
    # 1) running season: Bundesliga + cups, fixtures and player statistics
    fx = fixtures(BUNDESLIGA, season)
    bl_teams = set(fx.home_id) | set(fx.away_id)
    allfx = [fx]
    for lid in CUPS:
        try:
            c = fixtures(lid, season)
            allfx.append(c[c.home_id.isin(bl_teams) | c.away_id.isin(bl_teams)])
        except ApiError as e:
            print("  skipped", CUPS[lid], e)
    cur = pd.concat(allfx, ignore_index=True)
    cur.to_csv(f"{DIR}/fixtures_{season}.csv", index=False)
    update_player_matches(season, cur, bl_teams)
    # 2) squads (new signings, players without Bundesliga history)
    sq = []
    for tid in sorted(bl_teams):
        for t in get("players/squads", team=tid):
            for p in t.get("players", []):
                sq.append(dict(team_id=t["team"]["id"], team=t["team"]["name"], player_id=p["id"], name=p["name"],
                               age=p.get("age"), number=p.get("number"), position=p.get("position")))
    pd.DataFrame(sq).to_csv(f"{DIR}/squads.csv", index=False)
    # coaches (start/end per club: coach changes in the running season)
    co = []
    for tid in sorted(bl_teams):
        try:
            for c in get("coachs", team=tid):
                for j in c.get("career") or []:
                    if (j.get("team") or {}).get("id") == tid:
                        co.append(dict(team_id=tid, coach=c.get("name"), start=j.get("start"), end=j.get("end")))
        except ApiError as e:
            print("  coaches skipped", tid, e)
    if co:
        pd.DataFrame(co).to_csv(f"{DIR}/coaches.csv", index=False)
    # 3) all missing/doubtful entries of the running season
    inj = get("injuries", league=BUNDESLIGA, season=season)
    pd.DataFrame([dict(fixture_id=i["fixture"]["id"], date=i["fixture"]["date"][:10], team_id=i["team"]["id"],
                       team=i["team"]["name"], player_id=i["player"]["id"], name=i["player"]["name"],
                       type=i["player"].get("type"), reason=i["player"].get("reason")) for i in inj]
                 ).to_csv(f"{DIR}/injuries_season.csv", index=False)
    # 4) injury periods (start/end) of everyone in the current squads or the last two seasons
    pids = set(pd.DataFrame(sq).player_id)
    for s in (season - 1, season):
        p = f"{DIR}/player_matches_{s}.csv.gz"
        if os.path.exists(p):
            pids |= set(pd.read_csv(p, usecols=["player_id"]).player_id)
    sd = sidelined(sorted(pids))
    if len(sd):
        sd.to_csv(f"{DIR}/sidelined.csv", index=False)
    print(f"current season done: {len(cur)} fixtures, {len(sq)} squad players, {len(inj)} injury entries, "
          f"{len(sd)} sidelined periods ({used[0]} requests so far)")
    # 5) back-fill of finished seasons (once; cached afterwards)
    for s in HISTORY:
        if time.time() - T0 > TIME_BUDGET:
            print("back-fill paused, continues on the next run")
            break
        p = f"{DIR}/fixtures_{s}.csv"
        hfx = pd.read_csv(p) if os.path.exists(p) else fixtures(BUNDESLIGA, s)
        hfx.to_csv(p, index=False)
        update_player_matches(s, hfx, set(hfx.home_id) | set(hfx.away_id))
    print(f"API-Football: {used[0]} requests in {time.time() - T0:.0f} s")
