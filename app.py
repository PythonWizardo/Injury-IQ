"""InjuryIQ – muscle-injury risk for the coming matchday.

Start locally:  python3 -m streamlit run app.py
One path, end to end:  club and this week's numbers (input)  ->  XGBoost trained on 12 seasons of five top leagues (model)
                       ->  14-day risk + track record (prediction + confidence)  ->  recommended action.
The past seasons are only used to train and test the model; the app shows the coming matchday.
"""
import csv
import datetime as dt
import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from features import LABELS

st.set_page_config(page_title="InjuryIQ", page_icon="⚽", layout="wide")

GREEN, YELLOW, RED = "#2e9e5b", "#e0a800", "#d64545"
ICON = {"red": "🔴", "yellow": "🟡", "green": "🟢"}
PHASE = {"season_start": "season start", "winter": "winter", "final_stretch": "final stretch", "mid_season": "mid-season"}
MUSCLE = r"muscle|muscular|hamstring|thigh|calf|groin|adductor|torn|strain|pulled|tear"
EXCL = r"cruciate|ligament|meniscus|ankle|knee|bone|fracture|concussion|ill|flu|corona"
LOG = "logs/requests.csv"
EUROPE = ("Champions League", "Europa League", "Conference League")


# ------------------------------------------------------------------ data
@st.cache_resource
def load():
    import gzip
    m = pickle.load(gzip.open("app_data/model.pkl.gz", "rb")) if os.path.exists("app_data/model.pkl.gz") \
        else pickle.load(open("app_data/model.pkl", "rb"))
    w = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    inj = pd.read_pickle("app_data/injuries.pkl.gz")
    inj["end"] = inj.from_date + pd.to_timedelta(inj.days_missed.fillna(7), unit="D")
    inj["muscle"] = inj.injury_reason.str.contains(MUSCLE, case=False, na=False) & ~inj.injury_reason.str.contains(
        EXCL, case=False, na=False)
    return m, w, inj, shap.TreeExplainer(m["gbm"])


@st.cache_data(ttl=3600)
def load_live():
    out = []
    for f in ("live_fixtures", "live_national", "players_nt", "transfers_recent"):
        try:
            out.append(pd.read_csv(f"app_data/{f}.csv", parse_dates=["date"] if f.startswith("live") else
                                   (["transfer_date"] if f == "transfers_recent" else None)))
        except (OSError, ValueError):
            out.append(None)
    out.append(load_unavailable())
    return out


def load_unavailable():
    """Who is out: injury and suspension list of all clubs from API-Football, refreshed every morning."""
    try:
        return pd.read_csv("app_data/unavailable_api.csv", dtype=str)
    except (OSError, ValueError):
        return None


M, W, INJ, EXPL = load()
LIVE, NAT, PNT, TRANS, UNAV = load_live()
FEATS, THR, REL, LT = M["features"], M["thr"], M["reliability"], M["light_stats"]
CLUB_NAME = W.dropna(subset=["player_club_id"]).drop_duplicates("player_club_id").set_index("player_club_id").club.to_dict()


# ------------------------------------------------------------------ helpers
def light(r):
    return "red" if r >= THR["red"] else "yellow" if r >= THR["yellow"] else "green"


def phase(m):
    return "season_start" if m in (7, 8, 9) else "winter" if m in (12, 1) else "final_stretch" if m in (4, 5) else "mid_season"


def fmt(f, v):
    if pd.isna(v):
        return "–"
    if f in ("bench_jump", "same_group_before"):
        return "yes" if v else "no"
    if f in ("acr", "ewma_acwr"):
        return f"{v:.2f}"
    if f == "age":
        return f"{v:.0f} y"
    if f.startswith("min_"):
        return f"{v:.0f} min"
    if f.startswith("days_"):
        return f"{v:.0f} days"
    if f == "height_in_cm":
        return f"{v:.0f} cm"
    if f == "log_market_value":
        return f"€{10 ** v / 1e6:.1f}m"
    if f == "phase":
        return PHASE.get(v, str(v))
    return f"{v:.0f}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)


def to_X(rows):
    X = pd.DataFrame(rows)[FEATS]
    for c, cats in M["cats"].items():
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def scores(rows):
    return M["cal"].predict_proba(to_X(rows))[:, 1]


def drivers(row):
    sv = EXPL.shap_values(to_X([row]))
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.Series(sv[0], index=FEATS)


def track_record(r):
    b = REL[(REL.lo_edge <= r) & (r < REL.hi_edge)]
    b = REL.iloc[[-1]] if b.empty and r >= REL.hi_edge.max() else (REL.iloc[[0]] if b.empty else b)
    b = b.iloc[0]
    return b["rate"], b["ci_lo"], b["ci_hi"], int(b["size"])


ACTIONS = [
    ({"days_since_muscle_return", "days_since_return"},
     "Recently back from injury: build minutes up step by step and avoid two full games within 4 days."),
    ({"min_7d", "acr", "ewma_acwr", "bench_jump", "games_7d"},
     "Load spike: reduce minutes this week or start him on the bench in the next game."),
    ({"games_lt72h_21d", "club_games_14d", "club_games_next_14d", "games_14d", "eu_games_28d", "club_away_14d"},
     "Congested schedule: rotate him in one of the next two games."),
    ({"min_season", "min_prev_season", "full90_streak", "min_28d"},
     "Accumulated minutes: plan a rest game or a reduced training day."),
    ({"muscle_career", "days_missed_365d", "same_group_before", "muscle_365d", "last_muscle_days_missed", "any_inj_365d"},
     "Injury-prone profile: review individual prevention work (e.g. hamstring strength) with the medical staff."),
    ({"age"}, "Older player: add an extra recovery day after match day."),
]


def recommend(r, s):
    lv = light(r)
    if lv == "green":
        return ["No action needed: normal training and selection."]
    out = []
    for f in s[s > 0].sort_values(ascending=False).index[:6]:
        for feats, text in ACTIONS:
            if f in feats and text not in out:
                out.append(text)
    out = out[:2] or ["Review training load with the fitness coach."]
    if lv == "red":
        out.insert(0, "Discuss with the medical and fitness staff before the next match.")
    return out


def log_request(kind, **kw):
    key = (kind, tuple(sorted((k, str(v)) for k, v in kw.items())))
    done = st.session_state.setdefault("_logged", set())
    if key in done:
        return
    done.add(key)
    try:
        os.makedirs("logs", exist_ok=True)
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["timestamp_utc", "kind", "details"])
            w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), kind,
                        "; ".join(f"{k}={v}" for k, v in kw.items())])
    except OSError:
        pass


def injury_state(pid, t):
    """Injury history of a player as of Monday t (from the injury data)."""
    i = INJ[(INJ.player_id == pid) & (INJ.from_date < t)]
    mus = i[i.muscle]
    ended = i[i.end < t]
    mended = mus[mus.end < t]
    y365 = i[i.from_date >= t - pd.Timedelta(days=365)]
    return dict(
        muscle_365d=int((y365.muscle).sum()), muscle_career=int(len(mus)), same_group_before=int(len(mus) > 0),
        any_inj_365d=int(len(y365)), days_missed_365d=float(y365.days_missed.fillna(0).sum()),
        last_muscle_days_missed=float(mus.sort_values("from_date").days_missed.iloc[-1]) if len(mus) else np.nan,
        days_since_muscle_return=float((t - mended.end.max()).days) if len(mended) else np.nan,
        days_since_return=float((t - ended.end.max()).days) if len(ended) else np.nan,
        injured_now=bool(((i.from_date <= t) & (i.end >= t)).any()))


# ------------------------------------------------------------------ header: running season
today = pd.Timestamp.today().normalize()
monday = today - pd.Timedelta(days=today.weekday())
st.title("⚽ InjuryIQ")
if LIVE is None:
    st.error("Live fixtures are missing: run update_live.py.")
    st.stop()
bl = LIVE[LIVE.competition == "Bundesliga"]
done_games, open_games = bl[bl.finished], bl[~bl.finished]
ssn = int(LIVE.season.iloc[0])
next_md = int(open_games.matchday.min()) if len(open_games) else None
st.markdown(f"**Muscle-injury risk for the coming matchday** · Bundesliga {ssn}/{(ssn + 1) % 100:02d}, "
            f"{int(done_games.matchday.max())} matchdays played"
            + (f" · next: matchday {next_md} from {open_games.date.min():%a %d %b %Y}" if next_md else ""))

clubs = sorted(c for c in LIVE[LIVE.competition == "Bundesliga"].club.dropna().unique())
qp = st.query_params.get("club", "Borussia Dortmund")
c0, c1, c2, c3 = st.columns([2.2, 1, 1, 1])
club = c0.selectbox("Club", clubs, index=clubs.index(qp) if qp in clubs else 0)
cf = LIVE[LIVE.club == club]
last14 = cf[(cf.date < monday) & (cf.date >= monday - pd.Timedelta(days=14))]
next14 = cf[(cf.date >= monday) & (cf.date < monday + pd.Timedelta(days=14))]
c1.metric("Games last 14 days", len(last14))
c2.metric("Games next 14 days", len(next14))
c3.metric("European games next 14 d", int(next14.competition.isin(EUROPE).sum()))
recent = cf[cf.finished & (cf.date < monday)].tail(4)
coming = cf[cf.date >= monday].head(3)
st.caption("Last: " + " · ".join(f"{r.date:%d %b} {'vs' if r.home else 'at'} {r.opponent} {int(r.goals_for)}:{int(r.goals_against)}"
                                  for r in recent.itertuples()) +
           "  |  Next: " + " · ".join(f"{r.date:%a %d %b} {'vs' if r.home else 'at'} {r.opponent} ({r.competition})"
                                     for r in coming.itertuples()))
if NAT is not None and len(NAT):
    nd = NAT.sort_values("date").copy()
    nd["w"] = (nd.date.diff().dt.days.fillna(99) > 10).cumsum()
    wins = nd.groupby("w").agg(start=("date", "min"), end=("date", "max"))
    lw, nw = wins[wins.end < today].tail(1), wins[wins.start >= today].head(1)
    parts = ([f"last international window {lw.start.iloc[0]:%d %b}–{lw.end.iloc[0]:%d %b}"] if len(lw) else []) + \
            ([f"next {nw.start.iloc[0]:%d %b}–{nw.end.iloc[0]:%d %b %Y}"] if len(nw) else [])
    if parts:
        st.caption("National teams: " + ", ".join(parts) + ".")

tab_squad, tab_about = st.tabs(["This matchday", "How it works & limits"])

# ------------------------------------------------------------------ squad of the club, as of today
CUR = W[W.week == monday]  # this Monday, computed by the daily update from API-Football (minutes, injuries, fixtures)
LIVE_DATA = len(CUR) > 0
last_rows = W[W.season == W.season.max()].sort_values("week").groupby("player_id").tail(1)
cur_club = last_rows.set_index("player_id").club.to_dict()
if TRANS is not None:  # summer transfers: move players to their new club, drop those who left the league
    for r in TRANS[TRANS.transfer_date <= today].sort_values("transfer_date").itertuples():
        if r.player_id in cur_club and r.transfer_date > last_rows.set_index("player_id").week.get(r.player_id):
            cur_club[r.player_id] = CLUB_NAME.get(r.to_club_id)
squad = CUR[CUR.club == club] if LIVE_DATA else last_rows[last_rows.player_id.map(cur_club) == club]
season_avg = W[W.season == W.season.max()].groupby("player_id")[["min_7d", "min_28d", "games_7d", "games_lt72h_21d"]].mean()

club_unav = UNAV[UNAV.club == club] if UNAV is not None else pd.DataFrame(columns=["player", "status"])
out_names = set(club_unav[club_unav.status.fillna("Out") == "Out"].player)

with tab_squad:
    if len(club_unav):
        n_dbt = int((club_unav.status == "Doubtful").sum())
        st.markdown(f"**Not available ({len(out_names)})**" + (f" · **doubtful ({n_dbt})**" if n_dbt else "") +
                    ": players who are out get no risk score and count as injured teammates; doubtful players are "
                    "scored but marked")
        st.dataframe(club_unav[["player", "status", "reason", "fixture_date"]].fillna("–").rename(
            columns={"player": "Player", "status": "Status", "reason": "Reason", "fixture_date": "Reported for match on"}), hide_index=True, width="stretch")
        st.caption(f"Injury and suspension list as of {club_unav.as_of.dropna().max()}, refreshed every morning from "
                   "API-Football (players reported missing for the next Bundesliga match; until those reports are out, "
                   "the players who missed the club’s last match).")
    elif UNAV is not None:
        st.caption(f"No injured or suspended players reported for this club (API-Football, as of {UNAV.as_of.max()}).")
    else:
        st.warning("Injury list not loaded yet: it is fetched by the daily update (GitHub Action with API key).")
    if len(squad) < 15 and not LIVE_DATA:
        st.warning(f"Only {len(squad)} players of {club} have Bundesliga history in our data (newly promoted or many "
                   "new signings). Add the others as rows in “This week’s numbers”.")
    rows = []
    for b in (squad.itertuples() if LIVE_DATA else []):  # real numbers of this week
        rows.append({"Player": b.name, "Available": b.name not in out_names,
                     "Min. last 7 d": int(b.min_7d), "Min. last 28 d": int(b.min_28d), "Games last 7 d": int(b.games_7d),
                     "Days since muscle-injury return": b.days_since_muscle_return,
                     "Muscle injuries last 365 d": int(b.muscle_365d)})
    for b in ([] if LIVE_DATA else squad.itertuples()):
        stt = injury_state(b.player_id, monday)
        avg = season_avg.loc[b.player_id] if b.player_id in season_avg.index else None
        rows.append({"Player": b.name, "Available": not stt["injured_now"] and b.name not in out_names,
                     "Min. last 7 d": int(round(avg.min_7d)) if avg is not None else 0,
                     "Min. last 28 d": int(round(avg.min_28d)) if avg is not None else 0,
                     "Games last 7 d": int(round(avg.games_7d)) if avg is not None else 0,
                     "Days since muscle-injury return": stt["days_since_muscle_return"],
                     "Muscle injuries last 365 d": stt["muscle_365d"]})
    grid = pd.DataFrame(rows, columns=["Player", "Available", "Min. last 7 d", "Min. last 28 d", "Games last 7 d",
                                       "Days since muscle-injury return", "Muscle injuries last 365 d"])
    with st.expander("This week’s numbers: minutes and availability (click to test a what-if)", expanded=False):
        if LIVE_DATA:
            st.caption("Filled in automatically every morning from API-Football: minutes and games in all competitions, "
                       "injury history up to today, fixtures. Players who are out are unticked. Change a number only "
                       "to test a what-if; the table above is the real state.")
        else:
            st.caption("No data for this week yet (the daily update has not run): the numbers start as each player’s "
                       "average from last season and can be overwritten.")
        ed = st.data_editor(grid, hide_index=True, num_rows="dynamic", width="stretch", key=f"ed_{club}")

    # score every available player
    med = W[W.season == W.season.max()][FEATS].median(numeric_only=True)
    n_out = int((ed.Available == False).sum()) + len(out_names - set(ed.Player.dropna()))  # noqa: E712
    base_by_name = {b.name: b for b in squad.itertuples()}
    feats, names = [], []
    for e in ed.fillna({"Available": True}).itertuples(index=False):
        if not e.Available or pd.isna(e.Player):
            continue
        m7 = 0.0 if pd.isna(e[2]) else float(e[2])
        m28 = max(0.0 if pd.isna(e[3]) else float(e[3]), m7)
        g7 = 0 if pd.isna(e[4]) else int(e[4])
        b = base_by_name.get(e.Player)
        if LIVE_DATA and b is not None:  # real features of this week; only what the user changed is recomputed
            r = {f: getattr(b, f) for f in FEATS}
            if (m7, m28, g7) != (float(b.min_7d), max(float(b.min_28d), float(b.min_7d)), int(b.games_7d)):
                r.update(min_7d=m7, min_28d=m28, games_7d=g7, acr=m7 / (m28 / 4) if m28 else np.nan,
                         ewma_acwr=m7 / (m28 / 4) if m28 else np.nan, bench_jump=int(m7 >= 60 and m28 - m7 <= 15))
            if not pd.isna(e[5]):
                r["days_since_muscle_return"] = float(e[5])
            if not pd.isna(e[6]):
                r["muscle_365d"] = int(e[6])
            r["injured_teammates"] = max(int(b.injured_teammates), n_out)
            feats.append(r)
            names.append(e.Player)
            continue
        r = {f: med.get(f, np.nan) for f in FEATS} if b is None else {f: getattr(b, f) for f in FEATS}
        if b is None:
            r.update(position="Midfield", foot="right", age=25)
        else:
            r.update({k: v for k, v in injury_state(b.player_id, monday).items() if k in FEATS})
            r["age"] = b.age + (monday - b.week).days / 365.25
            r["min_prev_season"] = b.min_season
            r["days_since_coach_change"] = min(b.days_since_coach_change + (monday - b.week).days, 730)
        if not pd.isna(e[5]):
            r["days_since_muscle_return"] = float(e[5])
        r["muscle_365d"] = int(e[6]) if not pd.isna(e[6]) else r.get("muscle_365d", 0)
        weeks_in = max((monday - pd.Timestamp(f"{ssn}-08-15")).days / 7, 1)
        r.update(month=monday.month, phase=phase(monday.month), min_7d=m7, min_28d=m28,
                 acr=m7 / (m28 / 4) if m28 else np.nan, ewma_acwr=m7 / (m28 / 4) if m28 else np.nan,
                 games_7d=g7, games_14d=min(len(last14), g7 + int(m28 - m7 >= 60)),
                 games_lt72h_21d=int(g7 >= 2), bench_jump=int(m7 >= 60 and m28 - m7 <= 15),
                 full90_streak=int(m7 >= 90), min_season=m28 / 4 * weeks_in,
                 eu_games_28d=int(cf[(cf.date < monday) & (cf.date >= monday - pd.Timedelta(days=28))]
                                  .competition.isin(EUROPE).sum()) if m28 > 0 else 0,
                 club_games_14d=len(last14), club_games_next_14d=len(next14),
                 club_away_14d=int((~last14.home.astype(bool)).sum()), injured_teammates=n_out)
        feats.append(r)
        names.append(e.Player)

    if not feats:
        st.info("Add the players and their minutes above.")
        st.stop()
    risk = scores(feats)
    res = pd.DataFrame({"Player": names, "risk": risk})
    res["light"] = res.risk.map(light)
    res["Track record"] = [f"{track_record(x)[0]:.1%}" for x in risk]
    doubtful = set(club_unav[club_unav.status == "Doubtful"].player)
    res["Status"] = res.Player.map(lambda n: "doubtful" if n in doubtful else "fit")
    res = res.sort_values("risk", ascending=False).reset_index(drop=True)
    log_request("matchday", club=club, week=str(monday.date()), players=len(res), unavailable=n_out)

    k = st.columns(4)
    k[0].metric("Players available", len(res))
    for i, a in enumerate(["red", "yellow", "green"]):
        k[i + 1].metric(f"{ICON[a]} {a}", int((res.light == a).sum()))
    table = res.assign(Light=res.light.map(lambda a: f"{ICON[a]} {a}"), Risk=res.risk * 100)
    # the players who are out stay visible in the squad, at the bottom, without a score
    out_rows = club_unav[club_unav.status.fillna("Out") == "Out"]
    out_rows = out_rows[~out_rows.player.isin(table.Player)]
    table = pd.concat([table, pd.DataFrame({"Player": out_rows.player.values,
                                            "Status": ("out: " + out_rows.reason.fillna("injured")).values,
                                            "Light": "⛔ out", "Risk": np.nan, "Track record": "–"})], ignore_index=True)
    st.dataframe(table[["Player", "Status", "Light", "Risk", "Track record"]], hide_index=True, width="stretch",
                 column_config={"Risk": st.column_config.ProgressColumn("Risk next 14 days", format="%.1f%%",
                                                                        min_value=0, max_value=15),
                                "Track record": st.column_config.TextColumn(
                                    help="Share of past player-weeks with a similar score that were followed by a "
                                         "muscle injury (scored out-of-sample, 2018–2026)")})

    # ---------------------------------------------------------- one player: why, how sure, what to do, what if
    st.divider()
    pl = st.selectbox("Player", res.Player.tolist(),
                      format_func=lambda n: f"{ICON[res.set_index('Player').loc[n, 'light']]} {n} "
                                            f"({res.set_index('Player').loc[n, 'risk']:.1%})")
    rd = feats[names.index(pl)]
    rr = float(res.set_index("Player").loc[pl, "risk"])
    sd = drivers(rd)
    log_request("player", club=club, player=pl, risk=round(rr, 4))
    left, right = st.columns([2, 3])
    with left:
        st.metric(f"{pl}: risk of a muscle injury in the next 14 days", f"{rr:.1%}",
                  delta=f"{ICON[light(rr)]} {light(rr)}", delta_color="off")
        rate, lo, hi, n = track_record(rr)
        st.markdown(f"**How reliable is this?** Of {n:,} past player-weeks with a similar score, **{rate:.1%}** were "
                    f"followed by a muscle injury within 14 days (95% interval {lo:.1%}–{hi:.1%}); "
                    f"the average is {W.label.mean():.1%}.")
        box = {"red": st.error, "yellow": st.warning, "green": st.success}[light(rr)]
        box("**Recommended action**\n\n" + "\n".join(f"- {a}" for a in recommend(rr, sd)))
    with right:
        top = sd.reindex(sd.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[f"{LABELS[f]}: {fmt(f, rd[f])}" for f in top.index], orientation="h",
                               marker_color=[RED if v > 0 else GREEN for v in top.values]))
        fig.update_layout(height=330, margin=dict(l=0, r=0, t=30, b=0),
                          title="Why? (SHAP) red raises the risk, green lowers it")
        st.plotly_chart(fig, width="stretch")

    st.markdown("**What-if: planned minutes over the next 7 days**")
    a, b = st.columns([3, 2])
    plan = a.slider("Minutes", 0, 270, int(min(rd["min_7d"], 270)), step=15, key=f"wi_{club}_{pl}")
    sim = dict(rd)
    sim["min_28d"] = max(rd["min_28d"] - rd["min_7d"] + plan, plan)
    sim["min_7d"] = plan
    sim["acr"] = sim["ewma_acwr"] = plan / (sim["min_28d"] / 4) if sim["min_28d"] > 0 else np.nan
    sim["bench_jump"] = int(plan >= 60 and (rd["min_28d"] - rd["min_7d"]) <= 15)
    new = float(scores([sim])[0])
    b.metric("Risk with this plan", f"{new:.1%}", delta=f"{(new - rr) * 100:+.2f} pts", delta_color="inverse")
    if plan != int(min(rd["min_7d"], 270)):
        log_request("what_if", club=club, player=pl, minutes=plan, scenario=round(new, 4))
    st.caption("The model learned associations from past seasons, not causes: treat the what-if as a direction.")

    # ---------------------------------------------------------- weekly report
    st.divider()
    if st.button("Weekly report for the head coach", type="primary"):
        focus = res[res.light != "green"].head(5)
        lines = []
        for p_ in focus.Player:
            r_ = feats[names.index(p_)]
            s_ = drivers(r_)
            pos = s_[s_ > 0].sort_values(ascending=False).head(3)
            lines.append(f"- **{p_}** ({light(float(res.set_index('Player').loc[p_, 'risk']))}, "
                         f"{float(res.set_index('Player').loc[p_, 'risk']):.1%}): "
                         + "; ".join(f"{LABELS[f]}: {fmt(f, r_[f])}" for f in pos.index)
                         + f". → {recommend(float(res.set_index('Player').loc[p_, 'risk']), s_)[-1]}")
        text = (f"**{club}, week of {monday:%d %b %Y}** · next: " +
                (f"{coming.iloc[0].date:%a %d %b} {'vs' if coming.iloc[0].home else 'at'} {coming.iloc[0].opponent}"
                 if len(coming) else "–") +
                f"\n\n{int((res.light == 'red').sum())} red, {int((res.light == 'yellow').sum())} yellow of {len(res)} "
                f"available players ({n_out} unavailable).\n\n" + "\n".join(lines) +
                "\n\n_Statistical estimate; the decision stays with the staff._")
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                msg = anthropic.Anthropic().messages.create(
                    model="claude-haiku-5-5", max_tokens=500,
                    messages=[{"role": "user", "content": "Rewrite as a weekly report for a head coach, max. 120 words, "
                                                          "plain English, no diagnoses, keep all numbers:\n" + text}])
                text = msg.content[0].text
            except Exception as ex:  # noqa: BLE001
                st.warning(f"LLM unavailable ({type(ex).__name__}), using the template.")
        log_request("report", club=club, week=str(monday.date()))
        st.markdown(text)

# ------------------------------------------------------------------ model card
with tab_about:
    st.subheader("How InjuryIQ works")
    st.markdown(f"""
1. **Learned from the past:** 12 seasons (2014/15–2025/26) of the five top leagues, Bundesliga, Premier League,
   La Liga, Serie A and Ligue 1 (about 890,000 player-weeks, 9,500 players): minutes in all competitions, injury
   histories, fixtures, coaches, market values (public Transfermarkt datasets). Tested on the Bundesliga only.
2. **Question:** will this player suffer a **muscle injury in the next 14 days**?
3. **Model:** XGBoost (gradient-boosted trees) with 32 features (load, injury history, coming fixtures, injured
   teammates, club context), calibrated so that 5% means about 5 in 100. Chosen over LightGBM, CatBoost, logistic
   regression, a neural network and averages of them on the validation seasons.
4. **Honest testing:** choices made on the seasons 2020/21–2024/25, each predicted by a model trained only on
   earlier seasons; then **one** test on the unseen season 2025/26.
5. **This matchday:** fixtures, results and international windows of {ssn}/{(ssn + 1) % 100:02d} come from OpenLigaDB;
   minutes, squads and who is out from API-Football; all updated every morning.
""")
    tm = M.get("test_metrics")
    if tm is not None:
        t = tm[["AUC", "AUC_lo", "AUC_hi", "PR_AUC", "lift_top10"]].copy()
        t["AUC (95% interval)"] = [f"{a:.3f} ({l:.3f}–{h:.3f})" for a, l, h in zip(t.AUC, t.AUC_lo, t.AUC_hi)]
        t["Top-10% flagged: injured"] = [f"{x:.1f}× average" for x in t.lift_top10]
        st.markdown("**Results on the unseen season 2025/26** (350 muscle injuries in 13,045 player-weeks)")
        st.dataframe(t[["AUC (95% interval)", "PR_AUC", "Top-10% flagged: injured"]].rename(columns={"PR_AUC": "PR-AUC"}),
                     width="stretch")
    st.markdown(f"Traffic light: 🟡 from {THR['yellow']:.1%}, 🔴 from {THR['red']:.1%} (top 30% and top 10% of past "
                f"scores). In past seasons {LT.loc['red', 'rate']:.1%} of red player-weeks were followed by a muscle "
                f"injury, against {LT.loc['green', 'rate']:.1%} of green ones.")
    st.subheader("Limits and risks")
    st.markdown("""
- **Moderate signal.** The model ranks risk clearly better than chance and than a simple baseline, but most red
  weeks are *not* followed by an injury. It supports decisions, it does not make them, and it is not a diagnosis.
- **Live player data.** The running season comes from API-Football, joined to the past data by name and date (a
  few players may be matched wrongly or not at all). API-Football records far fewer injuries than Transfermarkt, so
  injuries after Sep 2026 are probably incomplete; the injury list of the next match is shown separately.
- **No training data.** GPS load, sleep and medical tests stay inside clubs.
- **Noisy labels.** Transfermarkt under-reports minor injuries; ~30,000 entries are only “unknown injury”.
- **Associations, not causes.** The what-if shows how the score moves, not what will happen.
- **Fairness and privacy.** Injury history is health data (GDPR): consent, access limited to medical staff, never
  for contracts or transfers.
- **Drift.** Retrain every season; every request is logged as a real-world test set.
""")
