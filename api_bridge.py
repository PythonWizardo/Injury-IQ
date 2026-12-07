"""Joins the API-Football data (app_data/api/, fetched by api_football.py) with the Transfermarkt tables.

* Clubs and players are matched by the games they played: same club, same date, same surname and (almost) the same
  minutes. Players who only appear in the running season are matched by full name and age via the current squads;
  players we cannot match (new to European football) get an id of their own (10,000,000 + API id).
* After the end of the Transfermarkt match data (28 Jun 2026) the running season comes from the API: appearances with
  minutes, fixtures (also the published future ones), coach changes, and injury periods ("sidelined") after the end
  of the public injury data (29 Sep 2026).
* Match statistics (duels, dribbles, fouls drawn, tackles, rating) of all API seasons, for the new load features.

`extend(tables)` returns the Transfermarkt tables with the API rows appended (same columns), plus the statistics.
Without app_data/api everything stays as it was.
"""
import glob
import os
import re
import unicodedata

import numpy as np
import pandas as pd

API = "app_data/api"
SYNTH = 10_000_000  # id offset for players/clubs not in the Transfermarkt data
COMP = {78: ("L1", "domestic_league"), 81: ("DFB", "domestic_cup"), 2: ("CL", "international_cup"),
        3: ("EL", "other"), 848: ("UCOL", "other")}  # same codes and types as Transfermarkt
POS = {"Goalkeeper": "Goalkeeper", "Defender": "Defender", "Midfielder": "Midfield", "Attacker": "Attack"}
MUSCLE_TYPES = r"muscle|muscular|hamstring|thigh|calf|groin|adductor|strain|pulled|tear"
NOT_INJURY = r"suspen|card|red|yellow|personal|international|rest|coach|national|birth|family"


def available():
    return os.path.isdir(API) and bool(glob.glob(f"{API}/player_matches_*.csv.gz"))


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", s).split()


def surname(s):
    t = norm(s)
    return t[-1] if t else ""


def initial(s):
    t = str(s).strip()
    return t[0].lower() if len(t) > 1 and t[1] == "." else None


def read_api():
    fx = pd.concat([pd.read_csv(f).assign(season=int(re.findall(r"(\d{4})", f)[-1]))
                    for f in glob.glob(f"{API}/fixtures_*.csv")], ignore_index=True)
    fx["date"] = pd.to_datetime(fx.date)
    pm = pd.concat([pd.read_csv(f) for f in glob.glob(f"{API}/player_matches_*.csv.gz")], ignore_index=True)
    pm = pm.merge(fx[["fixture_id", "date", "league_id", "season", "home_id", "away_id", "goals_home", "goals_away"]],
                  on="fixture_id", how="left")
    for c in ["minutes", "rating", "duels", "duels_won", "dribbles", "fouls_drawn", "fouls_committed", "tackles",
              "yellow", "red"]:
        pm[c] = pd.to_numeric(pm[c], errors="coerce")
    opt = {}
    for name in ("squads", "sidelined", "injuries_season", "coaches"):
        p = f"{API}/{name}.csv"
        opt[name] = pd.read_csv(p) if os.path.exists(p) else None
    return fx, pm, opt


def map_clubs(fx, games, club_games):
    """API team id -> Transfermarkt club id, by the Bundesliga match dates both have in common."""
    l1 = games[games.competition_id == "L1"][["game_id", "date"]].merge(club_games[["game_id", "club_id"]], on="game_id")
    tm = {c: set(g.date.dt.normalize()) for c, g in l1.groupby("club_id")}
    bl = fx[fx.league_id == 78]
    api = {}
    for side in ("home", "away"):
        for t, g in bl.groupby(f"{side}_id"):
            api.setdefault(t, set()).update(g.date.dt.normalize())
    out = {}
    for t, dates in api.items():
        best = max(tm, key=lambda c: len(tm[c] & dates))
        out[t] = best if len(tm[best] & dates) >= 5 else SYNTH + int(t)
    return out


def map_players(pm, app, names, club_map, squads):
    """API player id -> Transfermarkt player id."""
    a = pm[pm.minutes > 0][["player_id", "name", "team_id", "date", "minutes"]].copy()
    a["club_id"] = a.team_id.map(club_map)
    a["date"] = a.date.dt.normalize()
    t = app[["player_id", "player_club_id", "date", "minutes_played"]].rename(
        columns={"player_id": "tm_id", "player_club_id": "club_id"})
    j = a.merge(t, on=["club_id", "date"])
    tmn = names.drop_duplicates("player_id").set_index("player_id").name
    j["tm_name"] = j.tm_id.map(tmn)
    j["ok"] = [surname(x) in norm(y) and (initial(x) is None or (norm(y) or ["?"])[0][0] == initial(x))
               for x, y in zip(j.name, j.tm_name)]
    j = j[j.ok & ((j.minutes - j.minutes_played).abs() <= 3)]
    votes = j.groupby(["player_id", "tm_id"]).size().reset_index(name="n").sort_values("n", ascending=False)
    m = votes.drop_duplicates("player_id").set_index("player_id").tm_id.to_dict()
    # running-season players without match history: name (often "E. Dzeko") + age via the current squads
    if squads is not None:
        pl = names.dropna(subset=["name", "date_of_birth"]).copy()
        pl["tok"] = pl.name.map(norm)
        pl["age"] = (pd.Timestamp.today() - pl.date_of_birth).dt.days / 365.25
        pl["sur"] = pl.tok.map(lambda t: t[-1] if t else "")
        by_sur = {k: g for k, g in pl.groupby("sur")}
        taken = set(m.values())
        for r in squads.drop_duplicates("player_id").itertuples():
            if r.player_id in m or pd.isna(r.age):
                continue
            tok = norm(r.name)
            if not tok:
                continue
            g = by_sur.get(tok[-1])
            if g is None:
                continue
            g = g[(g.age - (r.age + 0.5)).abs() <= 1.0]
            ini = initial(r.name)
            if ini:
                keep = [t[0][0] == ini for t in g.tok]
            elif len(tok) > 1:
                keep = [" ".join(t) == " ".join(tok) for t in g.tok]
            else:
                keep = [True] * len(g)
            g = g[np.array(keep, dtype=bool) & ~g.player_id.isin(taken).to_numpy()]
            if len(g) == 1:
                m[r.player_id] = int(g.player_id.iloc[0])
                taken.add(int(g.player_id.iloc[0]))
    return m


def extend(games, app, club_games, players, inj, tm_end, inj_end, names):
    """Append the API data after the end of the Transfermarkt data. Returns the extended tables and statistics."""
    fx, pm, opt = read_api()
    club_map = map_clubs(fx, games, club_games)
    pmap = map_players(pm, app, names, club_map, opt["squads"])
    pm["tm_id"] = pm.player_id.map(pmap).fillna(SYNTH + pm.player_id).astype(int)
    pm["club_id"] = pm.team_id.map(club_map)
    print(f"API-Football: {len(club_map)} clubs, {pm.player_id.nunique()} players "
          f"({len(pmap)} matched to Transfermarkt)")

    # --- running season after the end of the Transfermarkt data -------------------------------------------------
    new_fx = fx[(fx.date > tm_end) & fx.league_id.isin(COMP)].drop_duplicates("fixture_id").copy()
    new_fx = new_fx[new_fx.home_id.isin(club_map) | new_fx.away_id.isin(club_map)]
    new_fx["game_id"] = 900_000_000 + new_fx.fixture_id
    new_fx["competition_id"] = new_fx.league_id.map(lambda x: COMP[x][0])
    new_fx["competition_type"] = new_fx.league_id.map(lambda x: COMP[x][1])
    g_new = new_fx[["game_id", "season", "date", "competition_type", "competition_id"]]
    # coach: the last Transfermarkt coach, replaced only by a coach the API lists as appointed after that
    last_tm = club_games.merge(games[["game_id", "date"]], on="game_id").dropna(subset=["own_manager_name"]) \
        .sort_values("date").groupby("club_id").agg(coach=("own_manager_name", "last"), last=("date", "max"))
    change = {}
    coaches = opt["coaches"]
    if coaches is not None and len(coaches):
        co = coaches.assign(start=pd.to_datetime(coaches.start, errors="coerce")).dropna(subset=["start"])
        for tid, g in co.groupby("team_id"):
            c = g.sort_values("start").iloc[-1]
            club = club_map.get(tid)
            if club in last_tm.index and c.start > last_tm.loc[club, "last"] and \
                    surname(c.coach) != surname(last_tm.loc[club, "coach"]):
                change[club] = (c.start, c.coach)
    cg_rows = []
    for r in new_fx.itertuples():
        for side, other, host in (("home", "away", "Home"), ("away", "home", "Away")):
            tid = getattr(r, f"{side}_id")
            if tid not in club_map:
                continue
            club = club_map[tid]
            coach = last_tm.coach.get(club, f"coach of {club}")
            if club in change and r.date >= change[club][0]:
                coach = change[club][1]
            cg_rows.append(dict(game_id=r.game_id, club_id=club, own_manager_name=coach, hosting=host,
                                own_goals=getattr(r, f"goals_{side}"), opponent_goals=getattr(r, f"goals_{other}"),
                                own_position=np.nan))
    cg_new = pd.DataFrame(cg_rows)
    print("coach changes in the running season:", {k: v[1] for k, v in change.items()})
    p_new = pm[(pm.date > tm_end) & (pm.minutes > 0) & pm.fixture_id.isin(new_fx.fixture_id)]
    a_new = pd.DataFrame(dict(game_id=900_000_000 + p_new.fixture_id, player_id=p_new.tm_id,
                              player_club_id=p_new.club_id, date=p_new.date.dt.normalize(),
                              minutes_played=p_new.minutes, competition_id=p_new.league_id.map(lambda x: COMP[x][0]),
                              yellow_cards=p_new.yellow.fillna(0)))

    # --- players new to the data (age, position from the squads) ------------------------------------------------
    pl_new = pd.DataFrame(columns=players.columns)
    syn = pm[pm.tm_id >= SYNTH].drop_duplicates("tm_id")
    if len(syn):
        sq = opt["squads"].drop_duplicates("player_id").set_index("player_id") if opt["squads"] is not None else None
        rows = []
        for r in syn.itertuples():
            info = sq.loc[r.player_id] if sq is not None and r.player_id in sq.index else None
            age = info.age if info is not None and pd.notna(info.age) else np.nan
            rows.append(dict(player_id=r.tm_id, _name=info["name"] if info is not None else r.name,
                             date_of_birth=pd.Timestamp.today() - pd.Timedelta(days=(age + 0.5) * 365.25)
                             if pd.notna(age) else pd.NaT,
                             position=POS.get(info.position) if info is not None else None))
        pl_new = pd.DataFrame(rows)

    # --- injuries after the end of the public injury data -------------------------------------------------------
    rev = {}
    for a_id, t_id in pmap.items():
        rev[a_id] = t_id
    sd = opt["sidelined"]
    inj_new = pd.DataFrame(columns=["player_id", "from_date", "end_date", "injury_reason", "days_missed"])
    if sd is not None and len(sd):
        sd = sd.copy()
        sd["start"], sd["end"] = pd.to_datetime(sd.start, errors="coerce"), pd.to_datetime(sd.end, errors="coerce")
        sd = sd[(sd.start > inj_end) & ~sd.type.fillna("").str.contains(NOT_INJURY, case=False)]
        sd["tm"] = sd.player_id.map(lambda x: rev.get(x, SYNTH + int(x)))
        inj_new = pd.DataFrame(dict(player_id=sd.tm, from_date=sd.start, end_date=sd.end, injury_reason=sd.type,
                                    days_missed=(sd.end - sd.start).dt.days))
    elif opt["injuries_season"] is not None and len(opt["injuries_season"]):  # fall-back: missed fixtures
        i = opt["injuries_season"].copy()
        i["date"] = pd.to_datetime(i.date)
        i = i[(i.date > inj_end) & ~i.reason.fillna("").str.contains(NOT_INJURY, case=False)]
        i["tm"] = i.player_id.map(lambda x: rev.get(x, SYNTH + int(x)))
        i = i.sort_values(["tm", "date"])
        i["spell"] = (i.groupby("tm").date.diff().dt.days.fillna(99) > 21).cumsum()
        s = i.groupby(["tm", "spell"]).agg(from_date=("date", "min"), end_date=("date", "max"),
                                            injury_reason=("reason", "first")).reset_index()
        s["from_date"] -= pd.Timedelta(days=3)
        inj_new = pd.DataFrame(dict(player_id=s.tm, from_date=s.from_date, end_date=s.end_date,
                                    injury_reason=s.injury_reason, days_missed=(s.end_date - s.from_date).dt.days))
    # still out today: open end
    inj_new.loc[inj_new.end_date.isna(), "days_missed"] = np.nan

    # --- match statistics for the new features ------------------------------------------------------------------
    # a statistic missing for a whole season is "not recorded" (NaN); otherwise a missing value means 0
    for c in ["duels", "dribbles", "fouls_drawn", "tackles"]:
        cov = pm[pm.minutes > 0].groupby("season")[c].apply(lambda x: x.notna().mean())
        ok = pm.season.map(cov).fillna(0) >= 0.3
        pm.loc[ok, c] = pm.loc[ok, c].fillna(0)
    st = pm[pm.minutes > 0][["tm_id", "date", "minutes", "duels", "dribbles", "fouls_drawn", "tackles", "rating"]]
    st = st.rename(columns={"tm_id": "player_id"})
    st["date"] = st.date.dt.normalize()
    clubs_new = {SYNTH + int(t): t for t, c in club_map.items() if c >= SYNTH}
    team_names = pd.concat([fx[["home_id", "home"]].set_axis(["id", "name"], axis=1),
                            fx[["away_id", "away"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id")
    team_names = team_names.set_index("id").name.to_dict()
    from update_injuries import club_of  # same club names as the fixtures in the app
    clubs_new = pd.DataFrame([dict(club_id=c, name=club_of(team_names.get(t, str(t)))) for c, t in clubs_new.items()],
                             columns=["club_id", "name"])
    names_new = pl_new[["player_id", "_name"]].rename(columns={"_name": "name"}) if len(pl_new) else \
        pd.DataFrame(columns=["player_id", "name"])
    pl_new = pl_new.drop(columns=["_name"], errors="ignore")
    return dict(games=pd.concat([games, g_new], ignore_index=True),
                app=pd.concat([app, a_new], ignore_index=True),
                club_games=pd.concat([club_games, cg_new], ignore_index=True),
                players=pd.concat([players, pl_new], ignore_index=True),
                inj=pd.concat([inj, inj_new], ignore_index=True),
                stats=st, clubs_new=clubs_new, names_new=names_new, app_new=a_new, inj_new=inj_new,
                club_map=club_map, player_map=pmap)


# --------------------------------------------------------------------------------------------------------------
# API-first tables: API-Football is the main source (one player id, minutes in all competitions, injury periods);
# Transfermarkt fills only what the API does not have: birth date, position, foot, height, market value, the coach
# of each past match, and the injury history of players for whom the API lists no injury period at all.
# --------------------------------------------------------------------------------------------------------------
def api_tables(games, app, club_games, players, vals, inj, names):
    fx, pm, opt = read_api()
    club_map = map_clubs(fx, games, club_games)
    pmap = map_players(pm, app, names, club_map, opt["squads"])
    comp = {**COMP, 79: ("L2", "domestic_league")}
    fx = fx[fx.league_id.isin(comp)].drop_duplicates("fixture_id").copy()
    fx["competition_id"] = fx.league_id.map(lambda x: comp[x][0])
    fx["competition_type"] = fx.league_id.map(lambda x: comp[x][1])
    g = fx[["fixture_id", "season", "date", "competition_type", "competition_id"]].rename(columns={"fixture_id": "game_id"})
    p = pm[(pm.minutes > 0) & pm.fixture_id.isin(fx.fixture_id)].drop_duplicates(["fixture_id", "player_id"])
    a = pd.DataFrame(dict(game_id=p.fixture_id, player_id=p.player_id.astype(int), player_club_id=p.team_id.astype(int),
                          date=p.date.dt.normalize(), minutes_played=p.minutes,
                          competition_id=p.league_id.map(lambda x: comp[x][0]), yellow_cards=p.yellow.fillna(0)))

    # coach of every match: Transfermarkt match sheets (same club, last match on or before that date); after the end
    # of the Transfermarkt data the API coach list (see extend); clubs never in the Transfermarkt data: one coach
    tm_cg = club_games.merge(games[["game_id", "date"]], on="game_id").dropna(subset=["own_manager_name"])
    tm_cg = tm_cg.sort_values("date")[["club_id", "date", "own_manager_name"]]
    rows = []
    for side, other, host in (("home", "away", "Home"), ("away", "home", "Away")):
        rows.append(pd.DataFrame(dict(game_id=fx.fixture_id, club_id=fx[f"{side}_id"].astype(int), date=fx.date,
                                      hosting=host, own_goals=fx[f"goals_{side}"], opponent_goals=fx[f"goals_{other}"],
                                      own_position=np.nan)))
    cg = pd.concat(rows, ignore_index=True)
    cg["tm_club"] = cg.club_id.map(club_map).fillna(-1).astype("int64")
    cg = cg.sort_values("date")
    tm_cg = tm_cg.rename(columns={"club_id": "tm_club"}).astype({"tm_club": "int64"})
    cg = pd.merge_asof(cg, tm_cg, on="date", by="tm_club", direction="backward")
    ext = extend(games, app, club_games, players, inj, app.date.max(), inj.from_date.max(), names)
    later = ext["club_games"].merge(ext["games"][["game_id", "date"]], on="game_id")
    later = later[later.game_id >= 900_000_000].assign(fixture_id=lambda d: d.game_id - 900_000_000)
    coach_later = {(int(r.fixture_id), int(r.club_id)): r.own_manager_name for r in later.itertuples()}
    tm_end = app.date.max()
    for i, r in enumerate(cg.itertuples()):
        if r.date > tm_end and (r.game_id, r.tm_club) in coach_later:
            cg.iat[i, cg.columns.get_loc("own_manager_name")] = coach_later[(r.game_id, r.tm_club)]
    cg["own_manager_name"] = cg.own_manager_name.fillna("coach of " + cg.club_id.astype(str))
    cg = cg.drop(columns=["date", "tm_club"])

    # player attributes and market values from Transfermarkt (via the matched id); otherwise from the squads
    ids = pd.Series(sorted(set(a.player_id) | set(pm.player_id.dropna().astype(int))))
    tm = ids.map(pmap)
    pl = players.set_index("player_id")
    attr = pl.reindex(tm.values).reset_index(drop=True)
    attr.insert(0, "player_id", ids.values)
    sq = opt["squads"].drop_duplicates("player_id").set_index("player_id") if opt["squads"] is not None else None
    if sq is not None:
        miss = attr.date_of_birth.isna() & attr.player_id.isin(sq.index)
        age = attr.loc[miss, "player_id"].map(sq.age)
        attr.loc[miss, "date_of_birth"] = pd.Timestamp.today() - pd.to_timedelta((age + 0.5) * 365.25, unit="D")
        miss = attr.position.isna() & attr.player_id.isin(sq.index)
        attr.loc[miss, "position"] = attr.loc[miss, "player_id"].map(sq.position).map(POS)
    inv = {}
    for api_id, tm_id in pmap.items():
        inv.setdefault(tm_id, api_id)
    v = vals[vals.player_id.isin(inv)].copy()
    v["player_id"] = v.player_id.map(inv)

    # injuries: API injury periods; Transfermarkt history for players the API lists none for
    sd = opt["sidelined"].copy() if opt["sidelined"] is not None else pd.DataFrame(columns=["player_id", "type", "start", "end"])
    sd["start"], sd["end"] = pd.to_datetime(sd.start, errors="coerce"), pd.to_datetime(sd.end, errors="coerce")
    sd = sd.dropna(subset=["start"])
    sd = sd[~sd.type.fillna("").str.contains(NOT_INJURY, case=False)]
    reason = sd.type.fillna("Unknown injury").str.replace(r"(?i).*bruise.*", "Bruise", regex=True) \
        .str.replace(r"(?i).*operation.*", "Operation", regex=True)
    i_api = pd.DataFrame(dict(player_id=sd.player_id.astype(int), from_date=sd.start, end_date=sd.end,
                              injury_reason=reason, days_missed=(sd.end - sd.start).dt.days))
    i_api = i_api.sort_values("days_missed", ascending=False).drop_duplicates(["player_id", "from_date"])
    no_api = [api_id for api_id in ids if api_id not in set(i_api.player_id) and api_id in pmap]
    i_tm = inj[inj.player_id.isin([pmap[x] for x in no_api])].copy()
    i_tm["player_id"] = i_tm.player_id.map(inv)
    i_tm = i_tm.dropna(subset=["player_id"])
    inj_all = pd.concat([i_api.assign(source="api"), i_tm.assign(source="transfermarkt")], ignore_index=True)
    print(f"API-first: {len(g)} games, {a.player_id.nunique()} players ({len(pmap)} linked to Transfermarkt), "
          f"injuries: {len(i_api)} API periods, {len(i_tm)} Transfermarkt entries for {len(no_api)} players without API data")
    st = pm[pm.minutes > 0][["player_id", "date", "minutes", "duels", "dribbles", "fouls_drawn", "tackles", "rating"]].copy()
    st["player_id"] = st.player_id.astype(int)
    st["date"] = st.date.dt.normalize()
    team_names = pd.concat([fx[["home_id", "home"]].set_axis(["id", "name"], axis=1),
                            fx[["away_id", "away"]].set_axis(["id", "name"], axis=1)]).drop_duplicates("id")
    from update_injuries import club_of
    clubs = pd.DataFrame(dict(club_id=team_names.id.astype(int), name=team_names.name.map(club_of)))
    full = names.set_index("player_id").name
    pnames = pm.drop_duplicates("player_id")[["player_id", "name"]].copy()
    pnames["player_id"] = pnames.player_id.astype(int)
    pnames["name"] = [full.get(pmap.get(x), n) if pmap.get(x) in full.index else n for x, n in zip(pnames.player_id, pnames.name)]
    return dict(games=g, app=a, club_games=cg, players=attr, vals=v, inj=inj_all, stats=st,
                clubs=clubs, names=pnames, player_map=pmap)
