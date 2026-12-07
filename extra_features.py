"""Candidate features from API-Football data that Transfermarkt does not have (used by test_ideas.py):

- national-team minutes outside tournaments (qualifiers, Nations League, friendlies); tournaments are already in
  the Transfermarkt minutes. API players are joined to Transfermarkt players by surname, initial and nationality.
- rest in hours instead of days, from the kick-off times of league, cup and European games.

Both are only built if api_football.py has downloaded the data (app_data/api/national, app_data/api/kickoffs).
"""
import glob
import os

import numpy as np
import pandas as pd

from api_bridge import initial, norm, surname

API = "app_data/api"
RAW = "daten/transfermarkt_dcaribou/"
HOUR = np.timedelta64(1, "h")

# name -> (features added, features replaced)
CANDIDATES = {
    "national-team minutes (7, 28 d) and games (14 d)": (["nt_min_7d", "nt_min_28d", "nt_games_14d"], {}),
    "load including national-team minutes": ([], {"min_7d": "min_7d_all", "min_28d": "min_28d_all", "acr": "acr_all"}),
    "rest in hours (kick-off times)": (["rest_h_last", "min_rest_h_21d", "games_lt72h_exact_21d"], {}),
}

# API country names that differ from Transfermarkt's
COUNTRY = {"usa": "united states", "south korea": "korea south", "korea republic": "korea south",
           "ivory coast": "cote d ivoire", "bosnia herzegovina": "bosnia herzegovina", "turkey": "turkiye",
           "republic of ireland": "ireland", "congo dr": "dr congo", "cape verde islands": "cape verde",
           "china pr": "china", "czechia": "czech republic", "north korea": "korea north", "iran": "iran",
           "gambia": "the gambia", "curacao": "curacao", "kosovo": "kosovo"}


def country_key(s):
    k = " ".join(norm(s))
    return COUNTRY.get(k, k)


def national_minutes(player_ids):
    files = glob.glob(f"{API}/national/pm/*.csv.gz")
    if not files:
        return None, None
    nt = pd.concat([pd.read_csv(f, usecols=["fixture_id", "team", "player_id", "name", "minutes"]) for f in files])
    fx = pd.concat([pd.read_csv(f, usecols=["fixture_id", "date"]) for f in glob.glob(f"{API}/national/fx/*.csv")])
    nt = nt.merge(fx.drop_duplicates("fixture_id"), on="fixture_id")
    nt["date"] = pd.to_datetime(nt.date)
    nt = nt[nt.minutes.fillna(0) > 0]
    start = nt.date.min()

    tm = pd.read_csv(RAW + "players.csv.gz", usecols=["player_id", "name", "country_of_citizenship"])
    tm = tm[tm.player_id.isin(player_ids)].dropna()
    tm["sur"], tm["ini"] = tm.name.map(surname), tm.name.map(lambda s: (norm(s) or [""])[0][:1])
    tm["ck"] = tm.country_of_citizenship.map(country_key)
    by_key = {k: g for k, g in tm.groupby(["sur", "ck"])}

    api = nt[["player_id", "name", "team"]].drop_duplicates("player_id")
    ids = {}
    for r in api.itertuples():
        cand = by_key.get((surname(r.name), country_key(r.team)))
        if cand is None:
            continue
        tok = norm(r.name)
        ini = initial(r.name) or (tok[0][:1] if len(tok) > 1 else None)
        if len(cand) > 1 and ini:
            cand = cand[cand.ini == ini]
        if len(cand) == 1:
            ids[r.player_id] = cand.player_id.iloc[0]
    nt["tm_id"] = nt.player_id.map(ids)
    print(f"national teams: {len(nt):,} appearances from {start.date()}, {nt.tm_id.notna().mean():.0%} joined to "
          f"Transfermarkt players of the five leagues ({len(ids):,} players)")
    return nt.dropna(subset=["tm_id"]).astype({"tm_id": int}), start


def window_sums(keys, events, value, days):
    """Per player-week: sum of `value` and count of events in the `days` days before the Monday."""
    out = np.zeros((len(keys), 2))
    ev = {p: (g.date.values.astype("datetime64[D]"), np.cumsum(g[value].values)) for p, g in
          events.sort_values("date").groupby("pid")}
    for p, g in keys.groupby("player_id"):
        if p not in ev:
            continue
        d, c = ev[p]
        t = g.week.values.astype("datetime64[D]")
        hi = np.searchsorted(d, t, side="left")
        lo = np.searchsorted(d, t - np.timedelta64(days, "D"), side="left")
        cs = np.concatenate([[0], c])
        out[keys.index.get_indexer(g.index)] = np.c_[cs[hi] - cs[lo], hi - lo]
    return out


def kickoff_times():
    """Transfermarkt game_id -> kick-off (UTC) for the games API-Football knows."""
    files = glob.glob(f"{API}/kickoffs/*.csv")
    if not files:
        return None
    ko = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).dropna(subset=["goals_home", "goals_away"])
    ko["kickoff"] = pd.to_datetime(ko.kickoff, utc=True)
    ko["date"] = ko.kickoff.dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    g = pd.read_csv(RAW + "games.csv.gz", usecols=["game_id", "competition_id", "date", "home_club_id", "away_club_id",
                                                   "home_club_goals", "away_club_goals"], parse_dates=["date"])
    comp = {78: "L1", 39: "GB1", 140: "ES1", 135: "IT1", 61: "FR1", 81: "DFB", 45: "FAC", 143: "CDR", 137: "CIT",
            2: "CL", 3: "EL"}
    ko["competition_id"] = ko.league_id.map(comp)
    # 1) unique matches on competition, date and score teach us which API club is which Transfermarkt club
    key = ["competition_id", "date", "goals_home", "goals_away"]
    g2 = g.rename(columns={"home_club_goals": "goals_home", "away_club_goals": "goals_away"})
    a = ko[ko.duplicated(key, keep=False) == False]  # noqa: E712
    b = g2[g2.duplicated(key, keep=False) == False]  # noqa: E712
    m = a.merge(b, on=key)
    team = pd.concat([m[["home_id", "home_club_id"]].set_axis(["api", "tm"], axis=1),
                      m[["away_id", "away_club_id"]].set_axis(["api", "tm"], axis=1)])
    team = team.groupby("api").tm.agg(lambda s: s.mode().iloc[0])
    # 2) every API game whose two clubs are known
    ko["home_club_id"], ko["away_club_id"] = ko.home_id.map(team), ko.away_id.map(team)
    out = ko.dropna(subset=["home_club_id", "away_club_id"]).merge(g, on=["date", "home_club_id", "away_club_id"])
    print(f"kick-off times: {out.game_id.nunique():,} Transfermarkt games ({len(team)} clubs joined)")
    return out.drop_duplicates("game_id").set_index("game_id").kickoff


def rest_hours(keys, kick):
    app = pd.read_csv(RAW + "appearances.csv.gz", usecols=["game_id", "player_id", "date", "minutes_played"],
                      parse_dates=["date"])
    app = app[app.player_id.isin(set(keys.player_id)) & (app.minutes_played.fillna(0) > 0)]
    ts = app.game_id.map(kick)
    covered = ts.notna()
    # games without a known kick-off: 15:30 local on the match day (about 14:00 UTC)
    ts = ts.dt.tz_localize(None).fillna(app.date + pd.Timedelta(hours=14))
    app = app.assign(ts=ts.values.astype("datetime64[m]"))
    print(f"rest in hours: {covered.mean():.0%} of the appearances have a kick-off time")
    by_p = {p: np.sort(g.ts.values) for p, g in app.groupby("player_id")}
    out = np.full((len(keys), 3), np.nan)
    for p, g in keys.groupby("player_id"):
        a = by_p.get(p)
        if a is None or len(a) < 2:
            continue
        gap = np.diff(a) / HOUR  # gap[i] = hours between game i and game i+1
        t = g.week.values.astype("datetime64[m]")
        k = np.searchsorted(a, t)  # games before the Monday: a[:k]
        j0 = np.searchsorted(a, t - np.timedelta64(21, "D"))
        rows = keys.index.get_indexer(g.index)
        for r, kk, jj in zip(rows, k, j0):
            if kk >= 2:
                out[r, 0] = gap[kk - 2]
            s = gap[max(jj, 1) - 1:kk - 1]
            if len(s):
                out[r, 1] = s.min()
                out[r, 2] = (s < 72).sum()
            else:
                out[r, 2] = 0
    return out



def build(keys):
    """keys: DataFrame with player_id and week. Returns the extra columns (same index) or None."""
    cols = {}
    if not os.path.exists(RAW + "players.csv.gz"):
        return None
    nt, start = national_minutes(set(keys.player_id))
    if nt is not None:
        ev = nt.rename(columns={"tm_id": "pid"})
        w7 = window_sums(keys, ev, "minutes", 7)
        w28 = window_sums(keys, ev, "minutes", 28)
        w14 = window_sums(keys, ev, "minutes", 14)
        before = (keys.week.values < np.datetime64(start)) if start is not None else np.zeros(len(keys), bool)
        cols["nt_min_7d"] = np.where(before, np.nan, w7[:, 0])
        cols["nt_min_28d"] = np.where(before, np.nan, w28[:, 0])
        cols["nt_games_14d"] = np.where(before, np.nan, w14[:, 1])
    kick = kickoff_times()
    if kick is not None:
        r = rest_hours(keys, kick)
        cols["rest_h_last"], cols["min_rest_h_21d"], cols["games_lt72h_exact_21d"] = r[:, 0], r[:, 1], r[:, 2]
    if not cols:
        return None
    return pd.DataFrame(cols, index=keys.index)


def add_load(df):
    """Load features with national-team minutes added (needs min_7d, min_28d and the nt_ columns)."""
    if "nt_min_7d" in df:
        df["min_7d_all"] = df.min_7d + df.nt_min_7d.fillna(0)
        df["min_28d_all"] = df.min_28d + df.nt_min_28d.fillna(0)
        df["acr_all"] = np.where(df.min_28d_all > 0, df.min_7d_all / (df.min_28d_all / 4), np.nan)
    return df
