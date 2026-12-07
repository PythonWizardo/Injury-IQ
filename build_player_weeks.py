"""Step 1 – builds the player-week table for InjuryIQ.

One row = (player, Monday). Label = a muscle injury starts within the next 14 days.
Every feature uses only information available BEFORE that Monday (no look-ahead).

Usage:  python3 build_player_weeks.py   ->  daten/player_weeks.csv
"""
import numpy as np
import pandas as pd

import glob
import os

if os.path.exists("daten/.incomplete") or not glob.glob("daten/transfermarkt_dcaribou/appearances.csv*"):
    print("raw data not available (download failed or not done): keeping the current app_data")
    raise SystemExit(0)
D = "daten/"


def src(rel):
    """daten/<rel>.csv or .csv.gz (update_data.py downloads .csv.gz; a Kaggle download gives .csv)."""
    for p in (D + rel + ".csv", D + rel + ".csv.gz"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(D + rel + ".csv(.gz)")


INJ_FILE = sorted(glob.glob(D + "verletzungen/player_injuries*.csv"), key=os.path.getmtime)[-1]
FIRST_SEASON = 2014  # season start year (2018 = 2018/19); the last season is the newest one in the data

MUSCLE = r"muscle|muscular|hamstring|thigh|calf|groin|adductor|torn|strain|pulled|tear"
EXCL = r"cruciate|ligament|meniscus|ankle|knee|bone|fracture|concussion|ill|flu|corona"
GROUPS = {"hamstring": r"hamstring|thigh|biceps femoris", "adductor_groin": r"adductor|groin", "calf": r"calf"}
DAY = np.timedelta64(1, "D")


def muscle_group(reason):
    r = str(reason).lower()
    for g, pat in GROUPS.items():
        if pd.Series([r]).str.contains(pat).iloc[0]:
            return g
    return "other_muscle"


def ewma(daily, span):
    """Exponentially weighted moving average of a daily series (index 0 = oldest day)."""
    a = 2 / (span + 1)
    out = np.empty(len(daily))
    s = 0.0
    for k, x in enumerate(daily):
        s = a * x + (1 - a) * s
        out[k] = s
    return out


# --- Load ----------------------------------------------------------------
games = pd.read_csv(src("transfermarkt_dcaribou/games"), usecols=["game_id", "season", "date", "competition_type", "competition_id"],
                    parse_dates=["date"])
app = pd.read_csv(src("transfermarkt_dcaribou/appearances"),
                  usecols=["game_id", "player_id", "player_club_id", "date", "minutes_played", "competition_id", "yellow_cards"],
                  parse_dates=["date"])
players = pd.read_csv(src("transfermarkt_dcaribou/players"),
                      usecols=["player_id", "date_of_birth", "position", "sub_position", "foot", "height_in_cm", "international_caps"],
                      parse_dates=["date_of_birth"])
vals = pd.read_csv(src("transfermarkt_dcaribou/player_valuations"), usecols=["player_id", "date", "market_value_in_eur"],
                   parse_dates=["date"])
club_games = pd.read_csv(src("transfermarkt_dcaribou/club_games"),
                         usecols=["game_id", "club_id", "own_manager_name", "hosting", "own_goals", "opponent_goals", "own_position"])
transfers = pd.read_csv(src("transfermarkt_dcaribou/transfers"), usecols=["player_id", "transfer_date", "from_club_id", "to_club_id"],
                        parse_dates=["transfer_date"])
inj = pd.read_csv(INJ_FILE, parse_dates=["from_date", "end_date"])
# match events: substitutions with the reason Transfermarkt records ("Injury", "Tactical", "Resting", ...)
ev = pd.read_csv(src("transfermarkt_dcaribou/game_events"), usecols=["date", "minute", "type", "player_id", "description"],
                 parse_dates=["date"])
subs = ev[ev.type == "Substitutions"].copy()

# API-Football: running season (minutes, fixtures, coaches, injuries after Sep 2026) and match statistics
import api_bridge  # noqa: E402

STATS = None
LABEL_END = inj.from_date.max()  # end of the Transfermarkt injury data: labels after it would come from API-Football,
# which lists far fewer injuries (README, "Comparing the two injury sources"), so they are not used for training
SOURCE = os.environ.get("INJURYIQ_SOURCE", "transfermarkt")  # "api": API-Football as the main source (see README)
OUT = "player_weeks.csv" if os.environ.get("INJURYIQ_LEAGUES", "L1") == "L1" else "player_weeks_top5.csv"
if SOURCE == "api":
    names_tm = pd.read_csv(src("transfermarkt_dcaribou/players"), usecols=["player_id", "name", "date_of_birth"],
                           parse_dates=["date_of_birth"])
    T = api_bridge.api_tables(games, app, club_games, players, vals, inj, names_tm)
    games, app, club_games, players, vals, inj, STATS = (T[k] for k in ("games", "app", "club_games", "players", "vals",
                                                                          "inj", "stats"))
    transfers, subs = transfers.iloc[0:0], subs.iloc[0:0]
    FIRST_SEASON = 2017  # API player data start in 2016/17, which serves as history for the first season
    OUT = "player_weeks_api.csv"
    pd.to_pickle({k: T[k] for k in ("clubs", "names", "app", "inj")}, D + "api_first.pkl")
elif api_bridge.available():
    names_tm = pd.read_csv(src("transfermarkt_dcaribou/players"), usecols=["player_id", "name", "date_of_birth"],
                           parse_dates=["date_of_birth"])
    try:
        EXT = api_bridge.extend(games, app, club_games, players, inj, app.date.max(), inj.from_date.max(), names_tm)
        games, app, club_games, players, inj = (EXT[k] for k in ("games", "app", "club_games", "players", "inj"))
        STATS = EXT["stats"]
        pd.to_pickle({k: EXT[k] for k in ("names_new", "clubs_new", "app_new", "inj_new")}, D + "api_extension.pkl")
    except Exception as e:  # never break the daily update: continue with the Transfermarkt data only
        import traceback; traceback.print_exc()
        print("API-Football data could not be joined:", type(e).__name__, e)
        if os.path.exists(D + "api_extension.pkl"):
            os.remove(D + "api_extension.pkl")
elif os.path.exists(D + "api_extension.pkl"):
    os.remove(D + "api_extension.pkl")
subs["reason"] = subs.description.fillna("").str.strip(", ")

# Running season: the newest season in the data. Weeks are built up to the newest match date, and a week's label
# is only "known" once the injury data reach 14 days past that Monday.
DATA_END = app.date.max()
if STATS is not None:  # API data are refreshed every day: the running season reaches today
    DATA_END = max(DATA_END, pd.Timestamp.today().normalize())
CURRENT = DATA_END.year if DATA_END.month >= 7 else DATA_END.year - 1
SEASONS = range(FIRST_SEASON, CURRENT + 1)
INJ_END = inj.from_date.max()
if STATS is not None:  # injury periods refreshed daily (allow 3 days for late reports)
    INJ_END = max(INJ_END, pd.Timestamp.today().normalize() - pd.Timedelta(days=3))
LAST_L1 = games[(games.season == CURRENT) & (games.competition_id == "L1")].date.max()
RUNNING = DATA_END <= LAST_L1 + pd.Timedelta(days=7)  # False once the season's last matchday is over
print(f"Data up to {DATA_END.date()} (season {CURRENT}/{(CURRENT + 1) % 100:02d}, {'running' if RUNNING else 'finished'}); "
      f"injuries up to {INJ_END.date()}")

# Bundesliga players (L1 appearances in the study period); load counts ALL competitions
app = app.merge(games[["game_id", "season", "competition_type"]], on="game_id", how="left")
LEAGUES = os.environ.get("INJURYIQ_LEAGUES", "L1").split(",")  # e.g. L1,GB1,ES1,IT1,FR1 for more training data
l1 = app[app.competition_id.isin(LEAGUES) & app.season.isin(SEASONS)]
l1_players = l1.player_id.unique()
app = app[app.player_id.isin(l1_players)].sort_values(["player_id", "date"])
inj = inj[inj.player_id.isin(l1_players)].copy()
vals = vals[vals.player_id.isin(l1_players)].sort_values(["player_id", "date"])
subs = subs[subs.player_id.isin(l1_players)].sort_values(["player_id", "date"])

inj["is_muscle"] = inj.injury_reason.str.contains(MUSCLE, case=False, na=False) & ~inj.injury_reason.str.contains(
    EXCL, case=False, na=False)
inj["group"] = np.where(inj.is_muscle, inj.injury_reason.map(muscle_group), None)
# an injury with no end date and no days missed that started in the last 60 days counts as still ongoing
ongoing = inj.end_date.isna() & inj.days_missed.isna() & (inj.from_date >= INJ_END - pd.Timedelta(days=60))
inj["end_date"] = inj.end_date.fillna(inj.from_date + pd.to_timedelta(inj.days_missed.fillna(7), unit="D"))
inj.loc[ongoing, "end_date"] = pd.Timestamp("2100-01-01")
inj["days_missed"] = inj.days_missed.fillna((inj.end_date - inj.from_date).dt.days)

# Club calendar: fixture dates per club and coach changes (from match sheets)
cg = club_games.merge(games[["game_id", "date"]], on="game_id").sort_values(["club_id", "date"])
cg["coach_change"] = cg.groupby("club_id").own_manager_name.transform(lambda s: s.ne(s.shift()) & s.shift().notna())
club_dates = {c: g.date.values for c, g in cg.groupby("club_id")}
club_away = {c: (g.hosting == "Away").values for c, g in cg.groupby("club_id")}
cg["points"] = np.select([cg.own_goals > cg.opponent_goals, cg.own_goals == cg.opponent_goals], [3, 1], 0)
club_points = {c: g.points.values for c, g in cg.groupby("club_id")}
club_pos = {c: (g.date.values[g.own_position.notna().values], g.own_position.dropna().values) for c, g in cg.groupby("club_id")}
transfers = transfers[transfers.player_id.isin(l1_players) & (transfers.from_club_id != transfers.to_club_id)]
tr_by_p = {p: np.sort(g.transfer_date.values.astype("datetime64[D]")) for p, g in transfers.groupby("player_id")}
coach_dates = {c: g.loc[g.coach_change, "date"].values for c, g in cg.groupby("club_id")}

# International windows: weekends in the season without a Bundesliga matchday (outside winter and summer break)
l1_days = np.sort(games[games.competition_id == "L1"].date.values.astype("datetime64[D]"))


def intl_break_before(t):
    """1 if the weekend before Monday t had no Bundesliga games although the season was running (FIFA window)."""
    m = pd.Timestamp(t).month
    if m in (6, 7, 8) or (m == 12 and pd.Timestamp(t).day > 18) or (m == 1 and pd.Timestamp(t).day < 20):
        return 0
    k = np.searchsorted(l1_days, t)
    before = l1_days[:k]
    after = l1_days[k:]
    no_games_last_weekend = len(before) == 0 or (t - before[-1]) / DAY > 4
    season_running = len(before) and (t - before[-1]) / DAY <= 16 and len(after) and (after[0] - t) / DAY <= 7
    return int(bool(no_games_last_weekend and season_running))


# --- Week grid -------------------------------------------------------------
# per player and season: Mondays between first and last L1 appearance
rows = []
for (pid, season), g in l1.groupby(["player_id", "season"]):
    league = g.competition_id.mode().iloc[0]
    end = max(g.date.max(), DATA_END) if (season == CURRENT and RUNNING) else g.date.max()  # running season: up to now
    for wk in pd.date_range(g.date.min().to_period("W").start_time, end, freq="W-MON"):
        rows.append((pid, season, wk, league))
pw = pd.DataFrame(rows, columns=["player_id", "season", "week", "league"])
pw = pw.sort_values("league").drop_duplicates(["player_id", "week"], keep="first")  # winter transfer: one row per week
print("Player-weeks before filter:", len(pw))

# --- Features --------------------------------------------------------------
feat = []
app_by_p = {p: g for p, g in app.groupby("player_id")}
inj_by_p = {p: g for p, g in inj.groupby("player_id")}
val_by_p = {p: (g.date.values, g.market_value_in_eur.values) for p, g in vals.groupby("player_id")}
sub_by_p = {p: (g.date.values.astype("datetime64[D]"), g.minute.values, g.reason.values) for p, g in subs.groupby("player_id")}
ST_COLS = ["minutes", "duels", "dribbles", "fouls_drawn", "tackles", "rating"]
st_by_p = {} if STATS is None else {p: (g.date.values.astype("datetime64[D]"), g[ST_COLS].to_numpy(float))
                                     for p, g in STATS.sort_values("date").groupby("player_id")}

for pid, g in pw.groupby("player_id"):
    a = app_by_p[pid]
    ad = a.date.values.astype("datetime64[D]")
    am = a.minutes_played.fillna(0).values.astype(float)
    aclub = a.player_club_id.values
    aeu = (a.competition_type == "international_cup").values
    ant = (a.competition_type == "national_team_competition").values
    ptr = tr_by_p.get(pid, np.array([], dtype="datetime64[D]"))
    ayc = a.yellow_cards.fillna(0).values
    sd, sm, sr = sub_by_p.get(pid, (np.array([], dtype="datetime64[D]"), np.array([]), np.array([])))
    s_inj = sr == "Injury"
    gaps = np.diff(ad).astype(int)
    # daily minutes series for EWMA load (acute 7 d, chronic 28 d)
    d0 = ad.min() - np.timedelta64(60, "D")
    d1 = np.datetime64(g.week.max(), "D")
    daily = np.zeros(int((d1 - d0) / DAY) + 1)
    inwin = ad <= d1
    np.add.at(daily, ((ad[inwin] - d0) / DAY).astype(int), am[inwin])
    ew_a, ew_c = ewma(daily, 7), ewma(daily, 28)

    i = inj_by_p.get(pid)
    if i is not None:
        i_from = i.from_date.values.astype("datetime64[D]")
        i_end = i.end_date.values.astype("datetime64[D]")
        i_mus = i.is_muscle.values
        i_days = i.days_missed.values.astype(float)
        i_grp = i.group.values
    std, stv = st_by_p.get(pid, (np.array([], dtype="datetime64[D]"), np.zeros((0, len(ST_COLS)))))
    vd, vv = val_by_p.get(pid, (np.array([], dtype="datetime64[ns]"), np.array([])))
    vd = vd.astype("datetime64[D]")

    for wk in g.week:
        t = np.datetime64(wk, "D")
        d = ((t - ad) / DAY).astype(int)  # days since game; >0 = in the past
        past = d > 0
        m7 = am[past & (d <= 7)].sum()
        m28 = am[past & (d <= 28)].sum()
        played = past & (am > 0)
        short = 0
        if len(gaps):
            idx = np.where(past & (d <= 21))[0]
            short = int(sum(1 for k in idx if k > 0 and gaps[k - 1] <= 4))
        jump = int(m7 >= 60 and am[past & (d > 7) & (d <= 35)].sum() <= 15)
        season_start = np.datetime64(f"{wk.year if wk.month >= 7 else wk.year - 1}-07-01")
        prev_start = season_start - np.timedelta64(365, "D")
        # consecutive most recent games with >= 85 minutes
        last = am[played][::-1]
        streak90 = int(np.argmin(np.append(last >= 85, False)))
        ti = int((t - d0) / DAY) - 1  # Sunday before the Monday
        ewa, ewc = ew_a[ti], ew_c[ti]
        club = aclub[past][-1] if past.any() else np.nan
        row = dict(player_id=pid, week=wk, min_7d=m7, min_28d=m28,
                   acr=(m7 / (m28 / 4)) if m28 > 0 else np.nan, games_lt72h_21d=short, bench_jump=jump,
                   # NEW: load pattern
                   games_7d=int((played & (d <= 7)).sum()), games_14d=int((played & (d <= 14)).sum()),
                   min_season=am[past & (ad >= season_start)].sum(),
                   min_prev_season=am[(ad >= prev_start) & (ad < season_start)].sum(),
                   full90_streak=streak90, ewma_acwr=(ewa / ewc) if ewc > 1 else np.nan,
                   eu_games_28d=int((played & aeu & (d <= 28)).sum()),
                   intl_break=intl_break_before(t),
                   # NEW: national-team tournaments (World Cup, Africa Cup) and club change
                   nt_tourn_min_120d=am[past & ant & (d <= 120)].sum(),
                   club_id=club)
        k = np.searchsorted(ptr, t) - 1
        row["days_since_transfer"] = min(int((t - ptr[k]) / DAY), 1500) if k >= 0 else 1500
        # NEW (events): substituted off with reason "Injury", early substitutions, rest substitutions, yellow cards
        ds = ((t - sd) / DAY).astype(int)
        sp = ds > 0
        row["inj_sub_7d"] = int((sp & s_inj & (ds <= 7)).sum())
        row["inj_sub_28d"] = int((sp & s_inj & (ds <= 28)).sum())
        row["inj_sub_365d"] = int((sp & s_inj & (ds <= 365)).sum())
        row["days_since_inj_sub"] = int(ds[sp & s_inj].min()) if (sp & s_inj).any() else np.nan
        row["early_sub_14d"] = int((sp & (ds <= 14) & (sm < 60) & ~s_inj).sum())
        row["rest_sub_28d"] = int((sp & (ds <= 28) & (sr == "Resting")).sum())
        row["yellow_28d"] = int(ayc[past & (d <= 28)].sum())
        # NEW: club context (fixture congestion, away games, coach change)
        if club in club_dates:
            cd = ((t - club_dates[club].astype("datetime64[D]")) / DAY).astype(int)
            w = (cd > 0) & (cd <= 14)
            row["club_games_14d"] = int(w.sum())
            row["club_away_14d"] = int((w & club_away[club]).sum())
            row["club_games_next_14d"] = int(((cd <= 0) & (cd > -14)).sum())  # published fixture list
            last5 = club_points[club][cd > 0][-5:]
            row["team_ppg_5"] = last5.mean() if len(last5) else np.nan  # team form: points per game, last 5 games
            pdts, ppos = club_pos[club]
            kp = np.searchsorted(pdts.astype("datetime64[D]"), t) - 1
            row["league_position"] = ppos[kp] if kp >= 0 else np.nan
            ch = ((t - coach_dates[club].astype("datetime64[D]")) / DAY).astype(int)
            ch = ch[ch > 0]
            row["days_since_coach_change"] = min(int(ch.min()), 730) if len(ch) else 730
        # NEW (API-Football match statistics): physical actions in the last 7 / 28 days
        dd = ((t - std) / DAY).astype(int)
        s28, s7, s120 = (dd > 0) & (dd <= 28), (dd > 0) & (dd <= 7), (dd > 0) & (dd <= 120)
        if s120.any() or (s28.any()):
            v28 = stv[s28]
            mins = np.nansum(v28[:, 0])
            def tot(v, j):  # NaN if the statistic was not recorded in these games
                return np.nansum(v[:, j]) if len(v) == 0 or not np.isnan(v[:, j]).all() else np.nan
            row["duels_28d"] = tot(v28, 1)
            row["duels_7d"] = tot(stv[s7], 1)
            row["dribbles_28d"] = tot(v28, 2)
            row["fouls_drawn_28d"] = tot(v28, 3)
            row["tackles_28d"] = tot(v28, 4)
            row["duels_p90_28d"] = row["duels_28d"] / mins * 90 if mins >= 90 else np.nan
            row["rating_28d"] = np.nanmean(v28[:, 5]) if s28.any() and not np.isnan(v28[:, 5]).all() else np.nan
        # NEW: market value (latest valuation BEFORE the Monday, log10 EUR)
        k = np.searchsorted(vd, t) - 1
        row["log_market_value"] = np.log10(vv[k]) if k >= 0 and vv[k] > 0 else np.nan

        # Injury history (only injuries that began before the Monday)
        y = dict(muscle_365d=0, days_since_return=np.nan, same_group_before=0, injured_now=0, label=0,
                 next_group=None, days_missed_next=np.nan, days_since_muscle_return=np.nan, muscle_career=0,
                 any_inj_365d=0, days_missed_365d=0.0, last_muscle_days_missed=np.nan)
        if i is not None:
            b = i_from < t
            y365 = b & (i_from >= t - np.timedelta64(365, "D"))
            y["muscle_365d"] = int((y365 & i_mus).sum())
            ended = b & (i_end < t)
            if ended.any():
                y["days_since_return"] = int((t - i_end[ended].max()) / DAY)
            mus_end = ended & i_mus
            if mus_end.any():
                y["days_since_muscle_return"] = int((t - i_end[mus_end].max()) / DAY)
            bm = b & i_mus
            if bm.any():
                y["last_muscle_days_missed"] = i_days[bm][np.argmax(i_from[bm])]
            y["muscle_career"] = int(bm.sum())
            y["any_inj_365d"] = int(y365.sum())
            y["days_missed_365d"] = float(np.nansum(i_days[y365]))
            y["injured_now"] = int(((i_from <= t) & (i_end >= t)).any())
            nxt = np.where(i_mus & (i_from >= t) & (i_from < t + np.timedelta64(14, "D")))[0]
            if len(nxt):
                k = nxt[np.argmin(i_from[nxt])]
                y["label"], y["next_group"], y["days_missed_next"] = 1, i_grp[k], i_days[k]
            y["same_group_before"] = int(bm.any())
        row.update(y)
        feat.append(row)

f = pd.DataFrame(feat)
# NEW: injured teammates on that Monday (players who must cover for them carry more load)
f["injured_teammates"] = f.groupby(["club_id", "week"]).injured_now.transform("sum") - f.injured_now
f["label_known"] = (f.week + pd.Timedelta(days=14) <= min(INJ_END, LABEL_END)).astype(int)
pw = pw.merge(f, on=["player_id", "week"]).merge(players, on="player_id", how="left")
pw["age"] = (pw.week - pw.date_of_birth).dt.days / 365.25
pw["month"] = pw.week.dt.month
pw["phase"] = pw.month.map(lambda m: "season_start" if m in (7, 8, 9) else "winter" if m in (12, 1)
                           else "final_stretch" if m in (4, 5) else "mid_season")
pw = pw.drop(columns="date_of_birth")

# Players who are currently injured cannot get a NEW injury -> excluded
pw = pw[pw.injured_now == 0].drop(columns="injured_now")

pw.to_csv(D + OUT, index=False)
print(pw.shape, "| positive rate:", round(pw.label.mean(), 4), "| players:", pw.player_id.nunique())
print(pw.groupby("season").label.agg(["size", "mean"]))
