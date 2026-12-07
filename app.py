"""InjuryIQ dashboard.

Start locally:  python3 -m streamlit run app.py        (needs app_data/, built by prepare_dashboard.py)
One path, end to end:  input (club, week, player or your own player profile)  ->  LightGBM model
                       ->  calibrated 14-day risk + track record (confidence)  ->  recommended action.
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

GRP = {"hamstring": "hamstring", "adductor_groin": "adductor/groin", "calf": "calf", "other_muscle": "muscle injury"}
PHASE = {"season_start": "season start", "winter": "winter", "final_stretch": "final stretch", "mid_season": "mid-season"}
GREEN, YELLOW, RED = "#2e9e5b", "#e0a800", "#d64545"
ICON = {"red": "🔴", "yellow": "🟡", "green": "🟢"}
LOG = "logs/requests.csv"


@st.cache_resource
def load():
    m = pickle.load(open("app_data/model.pkl", "rb"))
    return m, pd.read_pickle("app_data/weeks_scored.pkl.gz"), pd.read_pickle("app_data/injuries.pkl.gz"), shap.TreeExplainer(m["gbm"])


M, W, INJ, EXPL = load()


@st.cache_data(ttl=3600)
def load_live():
    """Current-season fixtures of all competitions and national-team matches (update_live.py, from OpenLigaDB)."""
    out = []
    for f in ("app_data/live_fixtures.csv", "app_data/live_national.csv", "app_data/players_nt.csv"):
        try:
            out.append(pd.read_csv(f, parse_dates=["date"] if "live_" in f else None))
        except (OSError, ValueError):
            out.append(None)
    return out


LIVE, NAT, PNT = load_live()
FEATS, THR, REL, LT = M["features"], M["thr"], M["reliability"], M["light_stats"]


# ------------------------------------------------------------------ helpers
def light(r):
    return "red" if r >= THR["red"] else "yellow" if r >= THR["yellow"] else "green"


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
    if f == "last_muscle_days_missed":
        return f"{v:.0f} days out"
    return f"{v:.0f}" if isinstance(v, (int, float, np.integer, np.floating)) else str(v)


def to_X(row):
    X = pd.DataFrame([row])[FEATS]
    for c, cats in M["cats"].items():
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def score(row):
    return float(M["cal"].predict_proba(to_X(row))[0, 1])


def drivers(row):
    sv = EXPL.shap_values(to_X(row))
    sv = sv[1] if isinstance(sv, list) else sv
    return pd.Series(sv[0], index=FEATS)


def track_record(r):
    """Confidence: how often were past out-of-sample scores in the same band followed by an injury?"""
    b = REL[(REL.lo_edge <= r) & (r < REL.hi_edge)]
    b = REL.iloc[[-1]] if b.empty and r >= REL.hi_edge.max() else (REL.iloc[[0]] if b.empty else b)
    b = b.iloc[0]
    return b["rate"], b["ci_lo"], b["ci_hi"], int(b["size"])


ACTIONS = [  # (features that point to it, action text)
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
        return lv, ["No action needed: normal training and selection."]
    pos = s[s > 0].sort_values(ascending=False)
    out = []
    for f in pos.index[:6]:
        for feats, text in ACTIONS:
            if f in feats and text not in out:
                out.append(text)
    out = out[:2] or ["Review training load with the fitness coach."]
    if lv == "red":
        out.insert(0, "Discuss with the medical and fitness staff before the next match.")
    return lv, out


def log_request(kind, **kw):
    """Log every request: the first real-world test set (club, week, player, score shown)."""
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
            w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), kind, "; ".join(f"{k}={v}" for k, v in kw.items())])
    except OSError:
        pass


def day(d):
    return pd.Timestamp(d).strftime("%d %b %Y")


def confidence_box(r):
    rate, lo, hi, n = track_record(r)
    st.markdown(f"**How reliable is this?** Of {n:,} past player-weeks with a similar score (all scored out-of-sample, "
                f"2018–2026), **{rate:.1%}** were followed by a muscle injury within 14 days "
                f"(95% interval {lo:.1%}–{hi:.1%}). The average is {W.label.mean():.1%}.")


def action_box(r, s):
    lv, acts = recommend(r, s)
    box = {"red": st.error, "yellow": st.warning, "green": st.success}[lv]
    box("**Recommended action**\n\n" + "\n".join(f"- {a}" for a in acts))


# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚽ InjuryIQ")
st.sidebar.caption("Muscle-injury risk for the next 14 days for Bundesliga players. Every score comes from a model "
                   "that only saw earlier seasons.")
seasons = sorted(W.season.unique(), reverse=True)
QP = st.query_params
season = st.sidebar.selectbox("Season", seasons, index=seasons.index(int(QP["season"])) if "season" in QP else 0,
                              format_func=lambda y: f"{y}/{str(y + 1)[2:]}")
Ws = W[W.season == season]
clubs = sorted(Ws.club.unique())
club_default = QP.get("club", "Bayern Munich")
club = st.sidebar.selectbox("Club", clubs, index=clubs.index(club_default) if club_default in clubs else 0)
weeks = sorted(Ws[Ws.club == club].week.unique())
wk_q = pd.Timestamp(QP["week"]) if "week" in QP else None
wk = st.sidebar.select_slider("Week (Monday)", options=weeks, value=wk_q if wk_q in weeks else weeks[-1],
                              format_func=day)
st.sidebar.markdown(f"**Traffic light**  \n🟡 from {THR['yellow']:.1%} · 🔴 from {THR['red']:.1%}")
st.sidebar.caption(f"Red = top 10% of scores. In past seasons {LT.loc['red', 'rate']:.1%} of red player-weeks were followed "
                   f"by a muscle injury, vs {LT.loc['green', 'rate']:.1%} of green ones.")
st.sidebar.caption(f"Public data up to the week of {day(W.week.max())}. For the current matchday use the tab "
                   "“This week (live)”.")
st.sidebar.caption("Decision support for coaching and medical staff, not a medical diagnosis.")

squad = Ws[(Ws.club == club) & (Ws.week == wk)].copy()
squad["light"] = squad.risk.map(light)
squad = squad.sort_values("risk", ascending=False)

tab1, tab2, tab_live, tab3, tab4, tab5 = st.tabs(["Squad overview", "Player & what-if", "This week (live)",
                                                  "Try your own player", "Weekly report", "How it works & limits"])

# ------------------------------------------------------------------ squad
with tab1:
    log_request("squad", club=club, week=str(pd.Timestamp(wk).date()))
    c = st.columns(4)
    c[0].metric("Players available", len(squad))
    for i, a in enumerate(["red", "yellow", "green"]):
        c[i + 1].metric(f"{ICON[a]} {a}", int((squad.light == a).sum()))
    show = squad.assign(Risk=squad.risk * 100, Light=squad.light.map(lambda a: ICON[a] + " " + a))
    show = show.assign(**{"Min. 7 d": squad.min_7d, "Min. 28 d": squad.min_28d,
                          "Days since muscle-injury return": squad.days_since_muscle_return})
    st.dataframe(show[["name", "position", "age", "Light", "Risk", "Min. 7 d", "Min. 28 d", "Days since muscle-injury return"]]
                 .rename(columns={"name": "Player", "position": "Position", "age": "Age"}),
                 hide_index=True, width="stretch",
                 column_config={"Risk": st.column_config.ProgressColumn("Risk 14 d", format="%.1f%%", min_value=0, max_value=15),
                                "Age": st.column_config.NumberColumn(format="%d")})
    st.caption("Players who are currently injured are not listed: they cannot suffer a new injury this week.")

# ------------------------------------------------------------------ player
with tab2:
    names_ = squad.name.tolist()
    S = squad.set_index("name")
    pl = st.selectbox("Player", names_, index=names_.index(QP["player"]) if QP.get("player") in names_ else 0,
                      format_func=lambda n: f"{ICON[S.loc[n, 'light']]} {n} ({S.loc[n, 'risk']:.1%})")
    row = squad[squad.name == pl].iloc[0]
    rd = row[FEATS].to_dict()
    pid = row.player_id
    hist = W[W.player_id == pid].sort_values("week")
    s = drivers(rd)
    log_request("player", club=club, week=str(pd.Timestamp(wk).date()), player=pl, risk=round(row.risk, 4))

    left, right = st.columns([3, 2])
    with left:
        st.subheader(f"{pl} · {row.position}, {row.age:.0f} y")
        fig = go.Figure(go.Scatter(x=hist.week, y=hist.risk, mode="lines", line=dict(color="#257de0", width=2), name="Risk"))
        fig.add_hline(y=THR["red"], line_dash="dot", line_color=RED)
        fig.add_hline(y=THR["yellow"], line_dash="dot", line_color=YELLOW)
        hit = hist[hist.label == 1]
        fig.add_trace(go.Scatter(x=hit.week, y=hit.risk, mode="markers", name="Muscle injury followed within 14 days",
                                 marker=dict(color=RED, size=11, symbol="x")))
        fig.add_vline(x=pd.Timestamp(wk).timestamp() * 1000, line_color="gray")
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(tickformat=".0%", title="14-day risk"),
                          legend=dict(orientation="h", y=1.15), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")
        if not row.get("label_known", 1):
            st.info("What actually happened: not known yet (the 14 days have not passed in the injury data).")
        elif row.label == 1:
            st.info(f"What actually happened: muscle injury within 14 days ({GRP.get(row.next_group, row.next_group)}, "
                    f"{row.days_missed_next:.0f} days out).")
        else:
            st.info("What actually happened: no muscle injury in the following 14 days.")
        i = INJ[(INJ.player_id == pid) & (INJ.from_date >= "2016-07-01") & (INJ.from_date < wk)].sort_values(
            "from_date", ascending=False)
        st.markdown("**Injury history before this week (since 2016)**")
        st.dataframe(i.assign(from_date=i.from_date.dt.strftime("%Y-%m-%d"))[["from_date", "injury_reason", "days_missed", "games_missed"]]
                     .rename(columns={"from_date": "Start", "injury_reason": "Type", "days_missed": "Days", "games_missed": "Games"}),
                     hide_index=True, width="stretch", height=200)
    with right:
        st.metric("Risk of a muscle injury in the next 14 days", f"{row.risk:.1%}",
                  delta=f"{ICON[light(row.risk)]} {light(row.risk)}", delta_color="off")
        confidence_box(row.risk)
        action_box(row.risk, s)
        top = s.reindex(s.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig2 = go.Figure(go.Bar(x=top.values, y=[f"{LABELS[f]}: {fmt(f, rd[f])}" for f in top.index], orientation="h",
                                marker_color=[RED if v > 0 else GREEN for v in top.values]))
        fig2.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0),
                           title="Why? (SHAP) red raises the risk, green lowers it")
        st.plotly_chart(fig2, width="stretch")

    st.markdown("### What-if: what happens if we rotate him?")
    a, b, c = st.columns([2, 2, 3])
    m7 = a.slider("Minutes over the next 7 days", 0, 270, int(min(rd["min_7d"], 270)), step=15,
                  help="Replaces the minutes of the last 7 days with the planned workload.")
    short = b.slider("Games with ≤4 days rest (21 d)", 0, 6, int(rd["games_lt72h_21d"]))
    sim = dict(rd)
    sim["min_28d"] = max(rd["min_28d"] - rd["min_7d"] + m7, m7)
    sim["min_7d"] = m7
    sim["acr"] = m7 / (sim["min_28d"] / 4) if sim["min_28d"] > 0 else np.nan
    sim["bench_jump"] = int(m7 >= 60 and (rd["min_28d"] - rd["min_7d"]) <= 15)
    sim["games_lt72h_21d"] = short
    new, base = score(sim), score(rd)
    with c:
        x, y_ = st.columns(2)
        x.metric("Current", f"{base:.1%}")
        y_.metric("Scenario", f"{new:.1%}", delta=f"{(new - base) * 100:+.2f} pts", delta_color="inverse")
    if (m7, short) != (int(min(rd["min_7d"], 270)), int(rd["games_lt72h_21d"])):
        log_request("what_if", player=pl, week=str(pd.Timestamp(wk).date()), minutes=m7, short_rest=short, scenario=round(new, 4))
    st.caption("Uses the model trained up to 2024/25, so “Current” can differ slightly from the score above for older "
               "seasons. Only the two inputs change; all other features stay as they are. The model learned associations "
               "from past data, not causes, so treat the scenario as a direction, not a guarantee.")

# ------------------------------------------------------------------ this week (live): the club's own current numbers
PH = lambda m: "season_start" if m in (7, 8, 9) else "winter" if m in (12, 1) else "final_stretch" if m in (4, 5) else "mid_season"
with tab_live:
    today = pd.Timestamp.today().normalize()
    if LIVE is not None:
        bl = LIVE[LIVE.competition == "Bundesliga"]
        done = bl[bl.finished]
        nxt_games = bl[~bl.finished]
        ssn = int(LIVE.season.iloc[0])
        st.success(f"**Season {ssn}/{(ssn + 1) % 100:02d}:** {int(done.matchday.max())} matchdays played, last game "
                   f"{done.date.max():%d %b %Y}" + (f"; next game {nxt_games.date.min():%a %d %b %Y}." if len(nxt_games) else ".")
                   + " Fixtures and results of Bundesliga, DFB-Pokal and European cups update daily (OpenLigaDB).")
        if NAT is not None and len(NAT):
            nd = NAT.copy()
            nd["gap"] = nd.date.diff().dt.days.fillna(99) > 10
            nd["window"] = nd.gap.cumsum()
            wins = nd.groupby("window").agg(start=("date", "min"), end=("date", "max"), done=("finished", "all"))
            last_w = wins[wins.end < today].tail(1)
            next_w = wins[wins.start >= today].head(1)
            txt = []
            if len(last_w):
                txt.append(f"last international window {last_w.start.iloc[0]:%d %b}–{last_w.end.iloc[0]:%d %b %Y}")
            if len(next_w):
                txt.append(f"next {next_w.start.iloc[0]:%d %b}–{next_w.end.iloc[0]:%d %b %Y}")
            if txt:
                st.caption("National teams: " + ", ".join(txt) + " (Nations League and internationals).")
        live_clubs = sorted(LIVE.club.dropna().unique())
        club_l = st.selectbox("Club", live_clubs, index=live_clubs.index(club) if club in live_clubs else 0, key="club_live")
    else:
        club_l = club
    st.subheader(f"This week: score {club_l} for the coming matchday")
    st.caption("Fixtures come in automatically. Player minutes and injuries of the running season are not in any open "
               "dataset, so the staff enter this week’s numbers from their own match sheets (or paste them from Excel). "
               "Each row starts with the player’s last known values; add or delete rows for new or departed players.")
    c1, c2, c3 = st.columns(3)
    monday = pd.Timestamp(c1.date_input("Monday of the matchday week", today - pd.Timedelta(days=today.weekday())))
    if LIVE is not None:
        cf = LIVE[LIVE.club == club_l]
        nxt_def = int(((cf.date >= monday) & (cf.date < monday + pd.Timedelta(days=14))).sum())
        last_def = int(((cf.date < monday) & (cf.date >= monday - pd.Timedelta(days=14))).sum())
        recent = cf[cf.finished & (cf.date < monday)].tail(5)
        coming = cf[cf.date >= monday].head(3)
        if len(recent) or len(coming):
            fmt_r = lambda r: f"{r.date:%d %b} {'vs' if r.home else 'at'} {r.opponent} {int(r.goals_for)}:{int(r.goals_against)}"
            fmt_c = lambda r: f"{r.date:%a %d %b} {'vs' if r.home else 'at'} {r.opponent} ({r.competition})"
            st.markdown("**Last results:** " + " · ".join(fmt_r(r) for r in recent.itertuples()) +
                        "  \n**Next:** " + " · ".join(fmt_c(r) for r in coming.itertuples()))
    else:
        nxt_def, last_def = 2, 2
    nxt_l = c2.number_input("Club fixtures in the next 14 days", 0, 6, nxt_def, key=f"nxt_live_{club_l}_{monday.date()}")
    last_l = c3.number_input("Club fixtures in the last 14 days", 0, 6, last_def, key=f"last_live_{club_l}_{monday.date()}")
    base = W[W.club == club_l].sort_values("week").groupby("player_id").tail(1)
    base = base[base.week >= base.week.max() - pd.Timedelta(days=120)].sort_values("name") if len(base) else base
    if base.empty:
        st.warning(f"{club_l} has no players in our data yet (newly promoted). Add the squad as rows below.")
        base = W[W.season == W.season.max()].head(0)
    grid = pd.DataFrame({
        "Player": base.name.values, "Available": True,
        "Min. last 7 d": base.min_7d.values.astype(int), "Min. last 28 d": base.min_28d.values.astype(int),
        "Games last 7 d": base.games_7d.values.astype(int), "Short-rest games 21 d": base.games_lt72h_21d.values.astype(int),
        "Days since muscle-injury return": (base.days_since_muscle_return + (monday - base.week).dt.days).values,
        "Muscle injuries last 365 d": base.muscle_365d.values.astype(int), "Muscle injuries career": base.muscle_career.values.astype(int)})
    if NAT is not None and PNT is not None and len(base):
        recent_nat = NAT[(NAT.date < monday) & (NAT.date >= monday - pd.Timedelta(days=14)) & NAT.finished]
        games_by_country = recent_nat.groupby("country").size()
        p = PNT.set_index("player_id")
        info = []
        for pid in base.player_id:
            if pid in p.index and p.loc[pid, "international_caps"] >= 1:
                c = p.loc[pid, "country_of_citizenship"]
                n = int(games_by_country.get(c, 0))
                info.append(f"{c}: {n} game{'s' if n != 1 else ''}" if n else f"{c}: –")
            else:
                info.append("")
        grid["National team, last 14 d"] = info
    if "National team, last 14 d" in grid:
        st.caption("“National team, last 14 d”: games of the player’s country for internationals (from the fixture list; "
                   "whether he played is not in open data). Shown for context, not used by the model: international "
                   "breaks did not improve it on past seasons.")
    ed = st.data_editor(grid, hide_index=True, num_rows="dynamic", width="stretch", key=f"live_{club_l}_{monday.date()}",
                        disabled=["National team, last 14 d"],
                        column_config={"Days since muscle-injury return": st.column_config.NumberColumn(help="Empty = never had one")})
    if st.button("Score this week", type="primary"):
        n_out = int((ed.Available == False).sum())  # noqa: E712
        out = []
        med = W[W.season == W.season.max()][FEATS].median(numeric_only=True)
        bmap = {n: b for n, (_, b) in zip(base.name, base.iterrows())}
        for _, e in ed.fillna({"Available": True}).iterrows():
            if not e.Available or pd.isna(e.Player) or pd.isna(e["Min. last 7 d"]) or pd.isna(e["Min. last 28 d"]):
                continue
            b = bmap.get(e.Player)
            if b is None:  # new player: typical values for everything not entered
                b = pd.Series({**{f: med.get(f, np.nan) for f in FEATS}, "position": "Midfield", "foot": "right",
                               "age": 25, "week": monday, "days_since_return": np.nan})
                for col in ("Games last 7 d", "Short-rest games 21 d", "Muscle injuries last 365 d", "Muscle injuries career"):
                    e[col] = 0 if pd.isna(e[col]) else e[col]
            r = b[FEATS].to_dict()
            dd = (monday - b.week).days
            m7, m28 = float(e["Min. last 7 d"]), float(e["Min. last 28 d"])
            r.update(age=b.age + dd / 365.25, month=monday.month, phase=PH(monday.month), min_7d=m7, min_28d=max(m28, m7),
                     acr=m7 / (max(m28, m7) / 4) if m28 else np.nan, ewma_acwr=m7 / (max(m28, m7) / 4) if m28 else np.nan,
                     games_7d=int(e["Games last 7 d"]), games_lt72h_21d=int(e["Short-rest games 21 d"]),
                     muscle_365d=int(e["Muscle injuries last 365 d"]), muscle_career=int(e["Muscle injuries career"]),
                     same_group_before=int(e["Muscle injuries career"] > 0), club_games_next_14d=nxt_l, club_games_14d=last_l,
                     injured_teammates=n_out, days_since_coach_change=min(r["days_since_coach_change"] + dd, 730),
                     days_since_muscle_return=e["Days since muscle-injury return"])
            if pd.notna(e["Days since muscle-injury return"]):
                r["days_since_return"] = min(r["days_since_return"] + dd, e["Days since muscle-injury return"]) \
                    if pd.notna(r["days_since_return"]) else e["Days since muscle-injury return"]
            rr = score(r)
            sd = drivers(r)
            top = sd.idxmax()
            out.append(dict(Player=e.Player, Light=f"{ICON[light(rr)]} {light(rr)}", Risk=rr * 100,
                            **{"Track record": f"{track_record(rr)[0]:.1%}", "Main reason": f"{LABELS[top]}: {fmt(top, r[top])}",
                               "Suggested action": recommend(rr, sd)[1][-1]}))
        if not out:
            st.warning("Enter minutes for at least one available player.")
            st.stop()
        res = pd.DataFrame(out).sort_values("Risk", ascending=False)
        log_request("live", club=club_l, week=str(monday.date()), players=len(res), unavailable=n_out)
        st.dataframe(res, hide_index=True, width="stretch",
                     column_config={"Risk": st.column_config.ProgressColumn("Risk 14 d", format="%.1f%%", min_value=0, max_value=15)})
        st.caption("Track record: share of past player-weeks with a similar score that were followed by a muscle injury. "
                   "Model trained on all completed seasons; unavailable players count as injured teammates.")

# ------------------------------------------------------------------ your own player (input -> model -> answer)
with tab3:
    st.subheader("Try it: enter a player profile")
    st.caption("For players outside our data or for “what if” questions. Fields you do not change keep typical values.")
    med = W[W.season == W.season.max()][FEATS].median(numeric_only=True)
    with st.form("own"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 17, 40, 27)
        pos = c1.selectbox("Position", M["cats"]["position"], index=M["cats"]["position"].index("Midfield"))
        m7f = c2.number_input("Minutes last 7 days", 0, 300, 90, step=15)
        m28f = c2.number_input("Minutes last 28 days", 0, 900, 300, step=15)
        gsh = c2.number_input("Games with ≤4 days rest (last 21 days)", 0, 6, 0)
        nxt = c2.number_input("Club fixtures in the next 14 days", 0, 6, 2)
        career = c3.number_input("Muscle injuries in career", 0, 30, 1)
        mus365 = c3.number_input("Muscle injuries last 365 days", 0, 10, 0)
        ret = c3.number_input("Days since return from last muscle injury (0 = never injured)", 0, 3000, 0)
        go_ = st.form_submit_button("Estimate risk", type="primary")
    if go_:
        r = {f: med.get(f, np.nan) for f in FEATS}
        r.update(dict(age=age, position=pos, foot="right", phase="mid_season", month=11, min_7d=m7f, min_28d=m28f,
                      acr=m7f / (m28f / 4) if m28f else np.nan, games_lt72h_21d=gsh, muscle_career=career,
                      muscle_365d=mus365, same_group_before=int(career > 0), club_games_next_14d=nxt,
                      days_since_muscle_return=ret if (ret and career) else np.nan,
                      days_since_return=ret if (ret and career) else np.nan,
                      games_7d=min(3, round(m7f / 80)), bench_jump=0))
        if not career:
            r.update(last_muscle_days_missed=np.nan, days_missed_365d=0, any_inj_365d=0)
        rr = score(r)
        sr = drivers(r)
        log_request("own_player", age=age, position=pos, min_7d=m7f, min_28d=m28f, career=career, risk=round(rr, 4))
        a, b = st.columns([1, 2])
        a.metric("Risk in the next 14 days", f"{rr:.1%}", delta=f"{ICON[light(rr)]} {light(rr)}", delta_color="off")
        with b:
            confidence_box(rr)
            action_box(rr, sr)

# ------------------------------------------------------------------ weekly report
with tab4:
    st.subheader(f"Weekly report · {club} · week of {day(wk)}")
    focus = squad[squad.light != "green"].head(5)
    facts = []
    for _, r in focus.iterrows():
        sd = drivers(r[FEATS].to_dict())
        pos_ = sd[sd > 0].sort_values(ascending=False).head(3)
        facts.append(dict(name=r["name"], position=r.position, risk=f"{r.risk:.1%}", light=r.light,
                          drivers=[f"{LABELS[f]}: {fmt(f, r[f])}" for f in pos_.index],
                          action=recommend(r.risk, sd)[1][-1]))
    n_red, n_yellow = int((squad.light == "red").sum()), int((squad.light == "yellow").sum())

    def template():
        t = (f"**Situation:** {n_red} player(s) in the red zone, {n_yellow} in yellow (squad of {len(squad)}, average risk "
             f"{squad.risk.mean():.1%}).\n\n")
        for f in facts:
            t += f"- **{f['name']}** ({f['position']}, {f['light']}, {f['risk']}): " + "; ".join(f["drivers"]) + f". → {f['action']}\n"
        return t + "\n_Statistical estimate from public match and injury data; the final decision stays with the staff._"

    if st.button("Generate weekly report", type="primary"):
        log_request("report", club=club, week=str(pd.Timestamp(wk).date()))
        text = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            try:
                import anthropic
                prompt = ("Write a weekly report for the head coach (max. 120 words, English, plain language, no diagnoses) "
                          f"on muscle-injury risk over the next 14 days. Club: {club}. {n_red} red, {n_yellow} yellow. "
                          f"Notable players with main drivers and suggested action: {facts}. End with 1-2 concrete rotation "
                          "recommendations. Briefly note that this is a statistical estimate.")
                r = anthropic.Anthropic().messages.create(model="claude-haiku-5-5", max_tokens=500,
                                                          messages=[{"role": "user", "content": prompt}])
                text = r.content[0].text
            except Exception as e:
                st.warning(f"LLM unavailable ({type(e).__name__}), using the template.")
        st.session_state["report"] = text or template()
    st.markdown(st.session_state.get("report", "_Click “Generate”. With `ANTHROPIC_API_KEY` set, an LLM writes the text "
                                                "from the model's facts; otherwise a template is used._"))

# ------------------------------------------------------------------ model card
with tab5:
    st.subheader("How InjuryIQ works")
    st.markdown("""
1. **Data:** public Bundesliga data, 2014/15–2025/26: match minutes in all competitions (Transfermarkt via the
   dcaribou dataset), injury history (Transfermarkt), fixtures and coaches. One row = one player in one week:
   155,186 player-weeks, 1,980 players.
2. **Question:** will this player suffer a **muscle injury in the next 14 days**? (2.4% of player-weeks: yes)
3. **Model:** LightGBM with 32 features (load, injury history, schedule incl. the fixtures of the next 14 days, injured teammates, club context), calibrated so that a score of
   5% means roughly 5 in 100.
4. **Honest testing:** settings chosen on seasons 2020/21–2024/25 (each scored by a model trained on earlier seasons
   only), then **one** test on the unseen season 2025/26.
""")
    tm = M.get("test_metrics")
    if tm is not None:
        t = tm[["AUC", "AUC_lo", "AUC_hi", "PR_AUC", "lift_top10"]].copy()
        t["AUC (95% interval)"] = [f"{a:.3f} ({l:.3f}–{h:.3f})" for a, l, h in zip(t.AUC, t.AUC_lo, t.AUC_hi)]
        t["Top-10% flagged: injured"] = [f"{x:.1f}× average" for x in t.lift_top10]
        st.markdown("**Results on the unseen season 2025/26** (350 muscle injuries in 13,045 player-weeks)")
        st.dataframe(t[["AUC (95% interval)", "PR_AUC", "Top-10% flagged: injured"]].rename(columns={"PR_AUC": "PR-AUC"}),
                     width="stretch")
    st.subheader("Limits and risks")
    st.markdown("""
- **Moderate signal.** The model ranks risk clearly better than chance and than a simple baseline, but most red
  weeks are *not* followed by an injury. It supports decisions, it does not make them.
- **No training data.** GPS load, sleep and medical tests stay inside clubs. With them, accuracy would rise; without
  them the model only sees match minutes.
- **Noisy labels.** Transfermarkt under-reports minor injuries and lists ~30,000 entries as “unknown injury”.
- **Associations, not causes.** The what-if shows how the score moves, not what will happen.
- **Fairness and privacy.** Injury history is health data: in a real club it falls under GDPR (consent, access
  limited to medical staff). The model must never be used for contract or transfer decisions about a player.
- **Drift.** In 2025/26 injuries were more frequent than before; the model slightly underestimated the level
  (2.3% predicted vs 2.7% actual). Retrain every season.
""")
    if os.path.exists(LOG):
        st.caption(f"Requests logged on this server so far: {sum(1 for _ in open(LOG)) - 1}")
