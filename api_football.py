"""Everything we take from API-Football (api-sports.io). Called by update_injuries.py in the daily update.

Writes app_data/api/, which the GitHub Action commits, so the next run only has to fetch what is new:
  fixtures_<season>.csv            Bundesliga, 2. Bundesliga and the cup games of their clubs
  player_matches_<season>.csv.gz   one row per player and match: minutes, position, rating, duels, dribbles,
                                   fouls, tackles, cards (fetched once per finished match)
  squads.csv, coaches.csv          current squads and coaches of the Bundesliga clubs
  injuries_season.csv              every "missing / doubtful" report of the running season
  sidelined.csv                    injury periods per player (type, start, end)
  kickoffs/<league>_<season>.csv   kick-off times of the five top leagues, their cups and European games
  national/                        national-team matches outside tournaments and the minutes per player

The first run fetches seasons 2016/17 onwards, about 8,000 requests, so it takes two days on the Pro plan
(7,500 a day). Later runs need a few hundred. If the daily limit is reached, the run stops cleanly and the
next one carries on.
"""
import datetime as dt
import glob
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
SECOND = 79                          # 2. Bundesliga: the past of promoted clubs and their players
HISTORY = range(2016, 2026)          # past seasons (player data start in 2016/17)
TIME_BUDGET = 20 * 60                # seconds per run (the whole Action must stay under 60 min); the rest follows the next day
T0 = time.time()
_lock = threading.Lock()
_last = [0.0]
used = [0]


class ApiError(RuntimeError):
    pass


class QuotaError(ApiError):
    """Daily request limit reached: stop for today, the next run continues."""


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
        except Exception as e:  # network hiccup: try again
            if attempt == 3:
                raise ApiError(f"{path}: {e}")
            time.sleep(2 * (attempt + 1))
            continue
        err = data.get("errors")
        if err and ("rateLimit" in str(err) or "requests" in str(err).lower() and "minute" in str(err).lower()):
            time.sleep(10)
            continue
        if err and ("limit" in str(err).lower() and "day" in str(err).lower() or "requests" in str(err)):
            raise QuotaError(str(err))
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


def update_player_matches(season, fx, teams):
    """Fetch player statistics for finished matches of the given clubs that are not cached yet (saved every 100)."""
    path = f"{DIR}/player_matches_{season}.csv.gz"
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["fixture_id"])
    done = set(old.fixture_id)
    todo = fx[fx.status.isin(["FT", "AET", "PEN"]) & ~fx.fixture_id.isin(done)
              & (fx.home_id.isin(teams) | fx.away_id.isin(teams))].fixture_id.drop_duplicates().tolist()
    n_new = 0
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(todo), 100):
            if time.time() - T0 > TIME_BUDGET:
                print(f"  time budget reached, {len(todo) - k} matches of {season} left for the next run")
                break
            new = [r for rows in ex.map(match_players, todo[k:k + 100]) for r in rows]
            if new:
                old = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
                old.to_csv(path, index=False)
                n_new += len(set(pd.DataFrame(new).fixture_id))
    print(f"  {season}: {n_new} new matches, {len(done) + n_new} cached")


def fixtures_cached(league, season, refresh=False):
    p = f"{DIR}/fx/{league}_{season}.csv"
    if os.path.exists(p) and not refresh:
        return pd.read_csv(p)
    os.makedirs(f"{DIR}/fx", exist_ok=True)
    f = fixtures(league, season)
    f.to_csv(p, index=False)
    return f


def sidelined(player_ids):
    rows = []
    ids = list(player_ids)
    batched = True
    for i in range(0, len(ids), 20):
        part = ids[i:i + 20]
        try:
            res = get("sidelined", players="-".join(map(str, part))) if batched else None
        except QuotaError:
            raise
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


def sidelined_update(pids, refresh):
    """Injury periods per player: fetched once per player, refreshed daily for the current squads."""
    p = f"{DIR}/sidelined.csv"
    have = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["player_id", "type", "start", "end"])
    fp = f"{DIR}/sidelined_fetched.csv"
    fetched = set(pd.read_csv(fp).player_id) if os.path.exists(fp) else set(have.player_id)
    todo = sorted((set(pids) - fetched) | set(refresh))
    for k in range(0, len(todo), 200):
        if time.time() - T0 > TIME_BUDGET + 600:
            print(f"  sidelined: {len(todo) - k} players left for the next run")
            break
        part = todo[k:k + 200]
        new = sidelined(part)
        have = pd.concat([have[~have.player_id.isin(part)], new], ignore_index=True)
        have.to_csv(p, index=False)
        fetched |= set(part)
        pd.DataFrame(dict(player_id=sorted(fetched))).to_csv(fp, index=False)
    print(f"  sidelined: {len(fetched)} players fetched, {len(have)} periods")


def run():
    if not os.environ.get("API_FOOTBALL_KEY", "").strip():
        print("API_FOOTBALL_KEY not set: API-Football data not refreshed.")
        return
    os.makedirs(DIR, exist_ok=True)
    try:
        _run()
    except QuotaError as e:
        print("daily request limit reached, the next run continues:", e)
    print(f"API-Football: {used[0]} requests in {time.time() - T0:.0f} s")


def season_fixtures(season, refresh):
    """Bundesliga + 2. Bundesliga + cup games of their clubs in one season."""
    bl = fixtures_cached(BUNDESLIGA, season, refresh)
    second = fixtures_cached(SECOND, season, refresh)
    teams = set(bl.home_id) | set(bl.away_id) | set(second.home_id) | set(second.away_id)
    parts = [bl, second]
    for lid in CUPS:
        try:
            c = fixtures_cached(lid, season, refresh)
            parts.append(c[c.home_id.isin(teams) | c.away_id.isin(teams)])
        except QuotaError:
            raise
        except ApiError as e:
            print("  skipped", CUPS[lid], season, e)
    allfx = pd.concat(parts, ignore_index=True).drop_duplicates("fixture_id")
    allfx.to_csv(f"{DIR}/fixtures_{season}.csv", index=False)
    return allfx, set(bl.home_id) | set(bl.away_id), teams


# ---------------------------------------------------------------- third model round (test_ideas.py)
# kick-off times: Bundesliga, Premier League, La Liga, Serie A, Ligue 1, DFB-Pokal, FA Cup, Copa del Rey,
# Coppa Italia, Champions League, Europa League
KICKOFF_LEAGUES = [78, 39, 140, 135, 61, 81, 45, 143, 137, 2, 3]
KO_COLS = ["fixture_id", "kickoff", "league_id", "season", "status", "home_id", "home", "away_id", "away",
           "goals_home", "goals_away"]


def kickoffs():
    """About 150 requests once, then the running season again every day (11 requests)."""
    os.makedirs(f"{DIR}/kickoffs", exist_ok=True)
    cur = season_now()
    for s in range(cur, 2013, -1):
        for lid in KICKOFF_LEAGUES:
            p = f"{DIR}/kickoffs/{lid}_{s}.csv"
            if os.path.exists(p) and s < cur:
                continue
            rows = [dict(fixture_id=f["fixture"]["id"], kickoff=f["fixture"]["date"], league_id=lid, season=s,
                         status=f["fixture"]["status"]["short"], home_id=f["teams"]["home"]["id"],
                         home=f["teams"]["home"]["name"], away_id=f["teams"]["away"]["id"],
                         away=f["teams"]["away"]["name"], goals_home=f["goals"]["home"], goals_away=f["goals"]["away"])
                    for f in get("fixtures", league=lid, season=s)]
            pd.DataFrame(rows, columns=KO_COLS).to_csv(p, index=False)
    print(f"  kick-off times up to date ({used[0]} requests so far)")


NT_TAKE = ("friendlies", "qualification", "nations league", "gold cup", "play-off")
NT_SKIP = ("women", "u17", "u18", "u19", "u20", "u21", "u23", "olymp", "youth", "club", "beach", "futsal")


def national_leagues():
    """National-team competitions outside the tournaments (those are already in the Transfermarkt minutes)."""
    p = f"{DIR}/national/leagues.csv"
    if os.path.exists(p) and time.time() - os.path.getmtime(p) < 7 * 86400:
        return pd.read_csv(p)
    rows = []
    for it in get("leagues", country="World"):
        name = it["league"]["name"]
        low = name.lower()
        if not any(x in low for x in NT_TAKE) or any(x in low for x in NT_SKIP):
            continue
        for s in it.get("seasons") or []:
            if s.get("year", 0) >= 2014:
                cov = ((s.get("coverage") or {}).get("fixtures") or {}).get("statistics_players")
                rows.append(dict(league_id=it["league"]["id"], name=name, season=s["year"], players=bool(cov)))
    out = pd.DataFrame(rows, columns=["league_id", "name", "season", "players"])
    out.to_csv(p, index=False)
    return out


def national():
    """Fixtures of all those competitions, then the player minutes of every finished match, newest first.
    Roughly 1,000-1,500 matches a year; spread over several days by the daily limit."""
    for d in ("fx", "pm"):
        os.makedirs(f"{DIR}/national/{d}", exist_ok=True)
    lg = national_leagues()
    lg = lg[lg.players].sort_values("season", ascending=False)
    this_year = dt.date.today().year
    fxs = []
    for r in lg.itertuples():
        p = f"{DIR}/national/fx/{r.league_id}_{r.season}.csv"
        if os.path.exists(p) and r.season < this_year - 1:
            f = pd.read_csv(p)
        else:
            f = fixtures(r.league_id, r.season)
            f.to_csv(p, index=False)
        fxs.append((r.league_id, r.season, f))
    print(f"  national teams: {len(lg)} competitions/seasons, "
          f"{sum(len(f) for *_, f in fxs):,} fixtures ({used[0]} requests so far)")
    left = 0
    with ThreadPoolExecutor(4) as ex:
        for lid, s, f in fxs:
            path = f"{DIR}/national/pm/{lid}_{s}.csv.gz"
            old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=["fixture_id"])
            todo = f[f.status.isin(["FT", "AET", "PEN"]) & ~f.fixture_id.isin(set(old.fixture_id))].fixture_id.tolist()
            for k in range(0, len(todo), 100):
                if time.time() - T0 > TIME_BUDGET:
                    left += len(todo) - k
                    break
                new = [x for rows in ex.map(match_players, todo[k:k + 100]) for x in rows]
                if new:
                    old = pd.concat([old, pd.DataFrame(new)], ignore_index=True)
                    old.to_csv(path, index=False)
    print("  national teams: " + (f"{left:,} matches left for the next run" if left else "all matches fetched"))


def _run():
    season = season_now()
    # 1) running season: fixtures and player minutes
    cur, bl_teams, teams = season_fixtures(season, refresh=True)
    update_player_matches(season, cur, teams)
    # 2) squads and coaches of the Bundesliga clubs
    sq = []
    for tid in sorted(bl_teams):
        for t in get("players/squads", team=tid):
            for p in t.get("players", []):
                sq.append(dict(team_id=t["team"]["id"], team=t["team"]["name"], player_id=p["id"], name=p["name"],
                               age=p.get("age"), number=p.get("number"), position=p.get("position")))
    pd.DataFrame(sq).to_csv(f"{DIR}/squads.csv", index=False)
    co = []
    for tid in sorted(bl_teams):
        try:
            for c in get("coachs", team=tid):
                for j in c.get("career") or []:
                    if (j.get("team") or {}).get("id") == tid:
                        co.append(dict(team_id=tid, coach=c.get("name"), start=j.get("start"), end=j.get("end")))
        except QuotaError:
            raise
        except ApiError as e:
            print("  coaches skipped", tid, e)
    if co:
        pd.DataFrame(co).to_csv(f"{DIR}/coaches.csv", index=False)
    # 3) all missing/doubtful reports of the running season
    inj = get("injuries", league=BUNDESLIGA, season=season)
    pd.DataFrame([dict(fixture_id=i["fixture"]["id"], date=i["fixture"]["date"][:10], team_id=i["team"]["id"],
                       team=i["team"]["name"], player_id=i["player"]["id"], name=i["player"]["name"],
                       type=i["player"].get("type"), reason=i["player"].get("reason")) for i in inj]
                 ).to_csv(f"{DIR}/injuries_season.csv", index=False)
    # 4) injury periods of the current squads, refreshed every day
    squad_ids = set(pd.DataFrame(sq).player_id)
    sidelined_update(squad_ids, refresh=squad_ids)
    print(f"current season done ({used[0]} requests so far)")
    # 5) for the third model round: kick-off times and national-team minutes (a failure here never stops the run)
    for step in (kickoffs, national):
        try:
            step()
        except QuotaError:
            raise
        except Exception as e:  # noqa: BLE001
            print(f"  {step.__name__} skipped: {type(e).__name__} {e}")
    # 6) past seasons, newest first: Bundesliga and cup games, then the injury periods of all those players,
    #    then the 2. Bundesliga
    hist = {}
    for s in sorted(HISTORY, reverse=True):
        if time.time() - T0 > TIME_BUDGET:
            print("back-fill paused, continues on the next run")
            return
        hfx, hbl, hteams = season_fixtures(s, refresh=False)
        hist[s] = (hfx, hteams)
        update_player_matches(s, hfx[hfx.league_id != SECOND], hbl)
    pids = set()
    for f in glob.glob(f"{DIR}/player_matches_*.csv.gz"):
        pids |= set(pd.read_csv(f, usecols=["player_id"]).player_id.dropna().astype(int))
    sidelined_update(pids, refresh=set())
    for s, (hfx, hteams) in hist.items():
        if time.time() - T0 > TIME_BUDGET:
            print("2. Bundesliga back-fill paused, continues on the next run")
            return
        update_player_matches(s, hfx[hfx.league_id == SECOND], hteams)
