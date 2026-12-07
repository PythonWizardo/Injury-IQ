"""InjuryIQ: muscle-injury risk for the coming Bundesliga matchday.

Run locally with:  python3 -m streamlit run app.py

The app reads what the daily update writes to app_data/: this week's features for every player (minutes,
injury history, fixtures), the list of players who are out, the fixtures, and the trained model. Nothing is
typed in by hand; the table under "This week's numbers" is only there to try out a what-if.
"""
import csv
import datetime as dt
import gzip
import os
import pickle

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

from features import LABELS

st.set_page_config(page_title="InjuryIQ", page_icon="⚽", layout="wide")

GREEN, RED = "#2e9e5b", "#d64545"
ICON = {"red": "🔴", "yellow": "🟡", "green": "🟢"}
PHASE = {"season_start": "season start", "winter": "winter", "final_stretch": "final stretch", "mid_season": "mid-season"}
EUROPE = ("Champions League", "Europa League", "Conference League")
LOG = "logs/requests.csv"


# ------------------------------------------------------------------ data
@st.cache_resource
def load_model():
    m = pickle.load(gzip.open("app_data/model.pkl.gz", "rb"))
    weeks = pd.read_pickle("app_data/weeks_scored.pkl.gz")
    return m, weeks, shap.TreeExplainer(m["gbm"])


@st.cache_data(ttl=3600)
def load_csv(name, dates=None):
    try:
        return pd.read_csv(f"app_data/{name}.csv", parse_dates=dates)
    except (OSError, ValueError):
        return None


M, W, EXPL = load_model()
FIXTURES = load_csv("live_fixtures", ["date"])
NATIONAL = load_csv("live_national", ["date"])
OUT_LIST = load_csv("unavailable_api")
FEATS, THR, REL, LT = M["features"], M["thr"], M["reliability"], M["light_stats"]


# ------------------------------------------------------------------ helpers
def light(r):
    return "red" if r >= THR["red"] else "yellow" if r >= THR["yellow"] else "green"


def fmt(f, v):
    """Feature value as it is shown next to the SHAP bars."""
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
    """Observed injury rate of past player-weeks with a similar score (out-of-sample)."""
    b = REL[(REL.lo_edge <= r) & (r < REL.hi_edge)]
    if b.empty:
        b = REL.iloc[[-1]] if r >= REL.hi_edge.max() else REL.iloc[[0]]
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
    """Up to three suggestions, picked from the features that push this player's risk up the most."""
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
    """Every view is written to logs/requests.csv once per session (our first real-world test data)."""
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


# ------------------------------------------------------------------ header
today = pd.Timestamp.today().normalize()
monday = today - pd.Timedelta(days=today.weekday())
st.title("⚽ InjuryIQ")
if FIXTURES is None:
    st.error("Fixtures are missing: run update_live.py.")
    st.stop()
bl = FIXTURES[FIXTURES.competition == "Bundesliga"]
done_games, open_games = bl[bl.finished], bl[~bl.finished]
ssn = int(FIXTURES.season.iloc[0])
next_md = int(open_games.matchday.min()) if len(open_games) else None
st.markdown(f"**Muscle-injury risk for the coming matchday** · Bundesliga {ssn}/{(ssn + 1) % 100:02d}, "
            f"{int(done_games.matchday.max())} matchdays played"
            + (f" · next: matchday {next_md} from {open_games.date.min():%a %d %b %Y}" if next_md else ""))

clubs = sorted(bl.club.dropna().unique())
qp = st.query_params.get("club", "Borussia Dortmund")
c0, c1, c2, c3 = st.columns([2.2, 1, 1, 1])
club = c0.selectbox("Club", clubs, index=clubs.index(qp) if qp in clubs else 0)
cf = FIXTURES[FIXTURES.club == club]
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
if NATIONAL is not None and len(NATIONAL):
    nd = NATIONAL.sort_values("date").copy()
    nd["w"] = (nd.date.diff().dt.days.fillna(99) > 10).cumsum()
    wins = nd.groupby("w").agg(start=("date", "min"), end=("date", "max"))
    lw, nw = wins[wins.end < today].tail(1), wins[wins.start >= today].head(1)
    parts = ([f"last international window {lw.start.iloc[0]:%d %b}–{lw.end.iloc[0]:%d %b}"] if len(lw) else []) + \
            ([f"next {nw.start.iloc[0]:%d %b}–{nw.end.iloc[0]:%d %b %Y}"] if len(nw) else [])
    if parts:
        st.caption("National teams: " + ", ".join(parts) + ".")

tab_squad, tab_about = st.tabs(["This matchday", "How it works & limits"])

# ------------------------------------------------------------------ squad: newest week from the daily update
week = W[W.season == W.season.max()].week.max()
squad = W[(W.week == week) & (W.club == club)]
club_out = OUT_LIST[OUT_LIST.club == club] if OUT_LIST is not None else pd.DataFrame(columns=["player", "status"])
out_names = set(club_out[club_out.status.fillna("Out") == "Out"].player)

with tab_squad:
    if week < monday:
        st.warning(f"The newest data are from the week of {week:%d %b %Y}: the daily update has not run since.")
    if len(club_out):
        n_dbt = int((club_out.status == "Doubtful").sum())
        st.markdown(f"**Not available ({len(out_names)})**" + (f" · **doubtful ({n_dbt})**" if n_dbt else "") +
                    ": players who are out get no score and count as injured teammates; doubtful players are scored "
                    "and marked")
        st.dataframe(club_out[["player", "status", "reason", "fixture_date"]].fillna("–").rename(
            columns={"player": "Player", "status": "Status", "reason": "Reason", "fixture_date": "Reported for match on"}),
            hide_index=True, width="stretch")
        st.caption(f"As of {club_out.as_of.dropna().max()}, from API-Football: the players reported missing for the "
                   "next Bundesliga match, or, until those reports come out, the players who missed the last one.")
    elif OUT_LIST is not None:
        st.caption(f"No injured or suspended players reported for this club (API-Football, {OUT_LIST.as_of.max()}).")

    grid = pd.DataFrame({"Player": squad.name, "Available": ~squad.name.isin(out_names),
                         "Min. last 7 d": squad.min_7d.astype(int), "Min. last 28 d": squad.min_28d.astype(int),
                         "Games last 7 d": squad.games_7d.astype(int),
                         "Days since muscle-injury return": squad.days_since_muscle_return,
                         "Muscle injuries last 365 d": squad.muscle_365d.astype(int)}).reset_index(drop=True)
    with st.expander("This week’s numbers (change them to try a what-if)", expanded=False):
        st.caption("Filled in every morning: minutes and games in all competitions, injury history and fixtures. "
                   "The squad table below uses these numbers; untick a player or change his minutes to see how the "
                   "scores move.")
        ed = st.data_editor(grid, hide_index=True, width="stretch", key=f"ed_{club}",
                            disabled=["Player"])

    # score everyone who is available; only what the user changed is recomputed
    n_out = int((~ed.Available).sum()) + len(out_names - set(ed.Player))
    base = {b.name: b for b in squad.itertuples()}
    feats, names = [], []
    for e, g in zip(ed.itertuples(index=False), grid.itertuples(index=False)):
        if not e.Available:
            continue
        b = base[e.Player]
        r = {f: getattr(b, f) for f in FEATS}
        m7, m28, g7 = float(e[2]), max(float(e[3]), float(e[2])), int(e[4])
        if (e[2], e[3], e[4]) != (g[2], g[3], g[4]):
            r.update(min_7d=m7, min_28d=m28, games_7d=g7, acr=m7 / (m28 / 4) if m28 else np.nan,
                     ewma_acwr=m7 / (m28 / 4) if m28 else np.nan, bench_jump=int(m7 >= 60 and m28 - m7 <= 15))
        if not pd.isna(e[5]):
            r["days_since_muscle_return"] = float(e[5])
        r["muscle_365d"] = int(e[6])
        r["injured_teammates"] = max(int(b.injured_teammates), n_out)
        feats.append(r)
        names.append(e.Player)

    if not feats:
        st.info(f"No player data for {club} in the week of {week:%d %b %Y}.")
        st.stop()
    risk = scores(feats)
    res = pd.DataFrame({"Player": names, "risk": risk})
    res["light"] = res.risk.map(light)
    res["Track record"] = [f"{track_record(x)[0]:.1%}" for x in risk]
    doubtful = set(club_out[club_out.status == "Doubtful"].player)
    res["Status"] = res.Player.map(lambda n: "doubtful" if n in doubtful else "fit")
    res = res.sort_values("risk", ascending=False).reset_index(drop=True)
    by_name = res.set_index("Player")
    log_request("matchday", club=club, week=str(week.date()), players=len(res), unavailable=n_out)

    k = st.columns(4)
    k[0].metric("Players available", len(res))
    for i, a in enumerate(["red", "yellow", "green"]):
        k[i + 1].metric(f"{ICON[a]} {a}", int((res.light == a).sum()))
    table = res.assign(Light=res.light.map(lambda a: f"{ICON[a]} {a}"), Risk=res.risk * 100)
    out_rows = club_out[(club_out.status.fillna("Out") == "Out") & ~club_out.player.isin(table.Player)]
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
                      format_func=lambda n: f"{ICON[by_name.loc[n, 'light']]} {n} ({by_name.loc[n, 'risk']:.1%})")
    rd = feats[names.index(pl)]
    rr = float(by_name.loc[pl, "risk"])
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
    st.caption("The model learned associations from past seasons, not causes: read the what-if as a direction.")

    # ---------------------------------------------------------- weekly report
    st.divider()
    if st.button("Weekly report for the head coach", type="primary"):
        lines = []
        for p_ in res[res.light != "green"].head(5).Player:
            r_, s_, risk_ = feats[names.index(p_)], drivers(feats[names.index(p_)]), float(by_name.loc[p_, "risk"])
            pos = s_[s_ > 0].sort_values(ascending=False).head(3)
            lines.append(f"- **{p_}** ({light(risk_)}, {risk_:.1%}): "
                         + "; ".join(f"{LABELS[f]}: {fmt(f, r_[f])}" for f in pos.index)
                         + f". → {recommend(risk_, s_)[-1]}")
        nxt = coming.iloc[0] if len(coming) else None
        text = (f"**{club}, week of {monday:%d %b %Y}** · next: "
                + (f"{nxt.date:%a %d %b} {'vs' if nxt.home else 'at'} {nxt.opponent}" if nxt is not None else "–")
                + f"\n\n{int((res.light == 'red').sum())} red, {int((res.light == 'yellow').sum())} yellow of {len(res)} "
                f"available players ({n_out} unavailable).\n\n" + "\n".join(lines)
                + "\n\n_Statistical estimate; the decision stays with the staff._")
        if os.environ.get("ANTHROPIC_API_KEY"):  # optional: let an LLM phrase the same facts
            try:
                import anthropic
                msg = anthropic.Anthropic().messages.create(
                    model="claude-haiku-5-5", max_tokens=500,
                    messages=[{"role": "user", "content": "Rewrite as a weekly report for a head coach, max. 120 words, "
                                                          "plain English, no diagnoses, keep all numbers:\n" + text}])
                text = msg.content[0].text
            except Exception as ex:  # noqa: BLE001
                st.warning(f"LLM unavailable ({type(ex).__name__}), showing the template.")
        log_request("report", club=club, week=str(week.date()))
        st.markdown(text)

# ------------------------------------------------------------------ model card
with tab_about:
    st.subheader("How InjuryIQ works")
    st.markdown(f"""
1. **Learned from the past:** 12 seasons (2014/15–2025/26) of the Bundesliga, Premier League, La Liga, Serie A and
   Ligue 1, about 890,000 player-weeks: minutes in all competitions, injury histories, fixtures, coaches and market
   values from the public Transfermarkt data. Validated and tested on the Bundesliga only.
2. **Question:** will this player get a **muscle injury in the next 14 days**?
3. **Model:** XGBoost with 32 features (load, injury history, coming fixtures, injured teammates, club context),
   calibrated so that 5% means about 5 in 100. We also tried LightGBM, CatBoost, logistic regression, a small
   neural network and averages of them.
4. **Testing:** every choice was made on the seasons 2020/21–2024/25, each predicted by a model that only knew the
   seasons before it; the season 2025/26 was kept aside as the test.
5. **This matchday:** fixtures and results of {ssn}/{(ssn + 1) % 100:02d} come from OpenLigaDB, minutes, squads and
   absences from API-Football. Both are updated every morning.
""")
    tm = M.get("test_metrics")
    if tm is not None:
        t = tm[["AUC", "AUC_lo", "AUC_hi", "PR_AUC", "lift_top10"]].copy()
        t["AUC (95% interval)"] = [f"{a:.3f} ({l:.3f}–{h:.3f})" for a, l, h in zip(t.AUC, t.AUC_lo, t.AUC_hi)]
        t["Top-10% flagged: injured"] = [f"{x:.1f}× average" for x in t.lift_top10]
        st.markdown("**Results on the test season 2025/26** (350 muscle injuries in 13,045 player-weeks)")
        st.dataframe(t[["AUC (95% interval)", "PR_AUC", "Top-10% flagged: injured"]].rename(columns={"PR_AUC": "PR-AUC"}),
                     width="stretch")
    st.markdown(f"Traffic light: 🟡 from {THR['yellow']:.1%}, 🔴 from {THR['red']:.1%} (top 30% and top 10% of past "
                f"scores). In past seasons {LT.loc['red', 'rate']:.1%} of red player-weeks were followed by a muscle "
                f"injury, against {LT.loc['green', 'rate']:.1%} of green ones.")
    st.subheader("Limits and risks")
    st.markdown("""
- **Moderate signal.** The model ranks risk clearly better than chance and than a simple baseline, but most red
  weeks are *not* followed by an injury. It helps the staff decide; it does not decide, and it is not a diagnosis.
- **Live data.** The running season comes from API-Football and is joined to the past data by name and date, so a
  few players may be matched wrongly or not at all. API-Football records far fewer injuries than Transfermarkt:
  injuries after Sep 2026 are probably incomplete, which is why the list of absences is shown separately.
- **What we cannot see.** GPS load, sleep and medical tests stay inside the clubs.
- **Noisy labels.** Transfermarkt misses minor injuries, and about 30,000 entries just say “unknown injury”.
- **Associations, not causes.** The what-if shows how the score moves, not what will happen.
- **Privacy and fairness.** Injury history is health data (GDPR): consent, access for the medical staff only, never
  used for contracts or transfers.
- **Drift.** The model has to be retrained every season; every request is logged as real-world test data.
""")
