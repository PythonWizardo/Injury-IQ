"""InjuryIQ: muscle-injury risk for the coming Bundesliga matchday.

Run locally with:  python3 -m streamlit run app.py

The app reads what the daily update writes to app_data/: this week's features for every player (minutes,
injury history, fixtures), the list of players who are out, the fixtures, and the trained model. Nothing is
typed in by hand; the what-if table is only there to try out changes.
"""
import base64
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

st.set_page_config(page_title="InjuryIQ", page_icon="🚦", layout="wide")

GREEN, RED = "#2e9e5b", "#d64545"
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
    if f.startswith("days_") or f == "last_muscle_days_missed":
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


# ------------------------------------------------------------------ look
INK, SKY, MUTED = "#10223a", "#1f6fb2", "#5b6b80"
LAMP = {"red": "#e5484d", "yellow": "#f5b400", "green": "#2e9e5b"}
st.markdown(f"""<style>
.block-container {{padding-top: 1.4rem; max-width: 1240px}}
header[data-testid="stHeader"] {{background: transparent}}
div[class*="st-key-card_"] {{background: #fff; border: 1px solid #dbe3ee !important; border-radius: 14px;
    box-shadow: 0 1px 3px rgba(16, 34, 58, .05); padding: 18px 20px}}
.iq-head {{background: {INK}; color: #fff; border-radius: 14px; padding: 18px 24px; margin-bottom: 14px}}
.iq-head h1 {{color: #fff; font-size: 30px; margin: 0; padding: 0}}
.iq-head p {{color: #c9d6e6; margin: 4px 0 0; font-size: 15px}}
.iq-kpi {{font-size: 13px; color: {MUTED}; margin: 0}}
.iq-kpi b {{display: block; font-size: 28px; color: {INK}; font-weight: 650}}
.iq-sec {{font-size: 13px; font-weight: 650; letter-spacing: .06em; text-transform: uppercase; color: {MUTED};
    margin: 0 0 6px}}
</style>""", unsafe_allow_html=True)


def lamp(colour=None, size=16):
    """A small traffic light (vertical), with one lamp lit; colour=None draws a dark one (player out)."""
    w, h = size * 0.62, size * 1.55
    r = size * 0.19
    circles = "".join(
        f'<circle cx="{w / 2:.1f}" cy="{h * y:.1f}" r="{r:.1f}" fill="{LAMP[c] if c == colour else "#3a4656"}"/>'
        for c, y in (("red", .2), ("yellow", .5), ("green", .8)))
    return (f'<svg width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w:.1f} {h:.1f}" style="vertical-align:middle">'
            f'<rect width="{w:.1f}" height="{h:.1f}" rx="{w * .3:.1f}" fill="#1c2733"/>{circles}</svg>')


def lamp_uri(colour):
    """The same traffic light as an image, for the clickable squad table."""
    svg = lamp(colour, 18).replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def kpi(col, label, value, icon=""):
    col.markdown(f'<p class="iq-kpi">{label}<b>{icon} {value}</b></p>', unsafe_allow_html=True)


# ------------------------------------------------------------------ header
today = pd.Timestamp.today().normalize()
monday = today - pd.Timedelta(days=today.weekday())
if FIXTURES is None:
    st.error("Fixtures are missing: run update_live.py.")
    st.stop()
bl = FIXTURES[FIXTURES.competition == "Bundesliga"]
done_games, open_games = bl[bl.finished], bl[~bl.finished]
ssn = int(FIXTURES.season.iloc[0])
next_md = int(open_games.matchday.min()) if len(open_games) else None
st.markdown(f'<div class="iq-head"><h1>InjuryIQ</h1><p>Muscle-injury risk, next 14 days · Bundesliga '
            f'{ssn}/{(ssn + 1) % 100:02d} · matchday {int(done_games.matchday.max())} played'
            + (f" · matchday {next_md} from {open_games.date.min():%a %d %b}" if next_md else "") + "</p></div>",
            unsafe_allow_html=True)

clubs = sorted(bl.club.dropna().unique())
qp = st.query_params.get("club", "Borussia Dortmund")
cf_all = FIXTURES
with st.container(border=True, key="card_top"):
    c0, c1, c2, c3 = st.columns([2.2, 1, 1, 1])
    club = c0.selectbox("Club", clubs, index=clubs.index(qp) if qp in clubs else 0)
    cf = cf_all[cf_all.club == club]
    last14 = cf[(cf.date < monday) & (cf.date >= monday - pd.Timedelta(days=14))]
    next14 = cf[(cf.date >= monday) & (cf.date < monday + pd.Timedelta(days=14))]
    kpi(c1, "Games, last 14 days", len(last14))
    kpi(c2, "Games, next 14 days", len(next14))
    kpi(c3, "European, next 14 days", int(next14.competition.isin(EUROPE).sum()))
    recent = cf[cf.finished & (cf.date < monday)].tail(4)
    coming = cf[cf.date >= monday].head(3)
    line = " · ".join(f"{r.date:%d %b} {'vs' if r.home else 'at'} {r.opponent} {int(r.goals_for)}:{int(r.goals_against)}"
                      for r in recent.itertuples())
    nxt = " · ".join(f"{r.date:%a %d %b} {'vs' if r.home else 'at'} {r.opponent} ({r.competition})"
                     for r in coming.itertuples())
    st.caption(f"Last: {line}  |  Next: {nxt}")
    if NATIONAL is not None and len(NATIONAL):
        nd = NATIONAL.sort_values("date").copy()
        nd["w"] = (nd.date.diff().dt.days.fillna(99) > 10).cumsum()
        wins = nd.groupby("w").agg(start=("date", "min"), end=("date", "max"))
        nw = wins[wins.start >= today].head(1)
        if len(nw):
            st.caption(f"Next international window: {nw.start.iloc[0]:%d %b}–{nw.end.iloc[0]:%d %b %Y}")

tab_squad, tab_about = st.tabs(["Matchday", "Model"])

# ------------------------------------------------------------------ squad: newest week from the daily update
week = W[W.season == W.season.max()].week.max()
squad = W[(W.week == week) & (W.club == club)]
club_out = OUT_LIST[OUT_LIST.club == club] if OUT_LIST is not None else pd.DataFrame(columns=["player", "status"])
out_names = set(club_out[club_out.status.fillna("Out") == "Out"].player)

with tab_squad:
    if week < monday:
        st.warning(f"Data from the week of {week:%d %b %Y}: the daily update has not run since.")
    grid = pd.DataFrame({"Player": squad.name, "Available": ~squad.name.isin(out_names),
                         "Min. 7 d": squad.min_7d.astype(int), "Min. 28 d": squad.min_28d.astype(int),
                         "Games 7 d": squad.games_7d.astype(int),
                         "Days since muscle injury": squad.days_since_muscle_return,
                         "Muscle injuries 365 d": squad.muscle_365d.astype(int)}).reset_index(drop=True)

    # what-if edits (the table itself sits at the bottom of the squad card): apply them before scoring
    ed = grid.copy()
    for i, change in st.session_state.get(f"ed_{club}", {}).get("edited_rows", {}).items():
        for col, val in change.items():
            ed.loc[int(i), col] = val

    # score everyone who is available; only what was changed is recomputed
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
    res["hit"] = [track_record(x)[0] for x in risk]
    doubtful = set(club_out[club_out.status == "Doubtful"].player)
    res = res.sort_values("risk", ascending=False).reset_index(drop=True)
    by_name = res.set_index("Player")
    log_request("matchday", club=club, week=str(week.date()), players=len(res), unavailable=n_out)

    # squad (click a row) on the left, the selected player on the right
    reason_of = dict(zip(club_out.player, club_out.reason.fillna("")))
    table = pd.DataFrame({
        "": [lamp_uri(x) for x in res.light],
        "Player": res.Player,
        "Risk": res.risk * 100,
        "Similar scores": res.hit * 100,
        "Note": [("doubtful" + (f": {reason_of[p]}" if reason_of.get(p) else "")) if p in doubtful else ""
                 for p in res.Player]})
    left, right = st.columns([5, 4], gap="medium")
    with left:
        with st.container(border=True, key="card_squad"):
            st.markdown('<p class="iq-sec">Squad · click a player</p>', unsafe_allow_html=True)
            k = st.columns(4)
            kpi(k[0], "Available", len(res))
            for i, a in enumerate(["red", "yellow", "green"]):
                kpi(k[i + 1], a.capitalize(), int((res.light == a).sum()), lamp(a, 15))
            pick = st.dataframe(
                table, hide_index=True, width="stretch", height=36 * (len(table) + 1) + 4, row_height=36,
                key=f"sq_{club}", on_select="rerun", selection_mode="single-cell",
                column_config={
                    "": st.column_config.ImageColumn("", width=34),
                    "Player": st.column_config.TextColumn("Player"),
                    "Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=15, format="%.1f%%",
                                                            color="#5b6b80"),
                    "Similar scores": st.column_config.NumberColumn(
                        "Similar scores", format="%.1f%%",
                        help="Share of past player-weeks at this risk level that ended in a muscle injury"),
                    "Note": st.column_config.TextColumn("Note")})
            with st.expander("What-if: change minutes or availability"):
                st.data_editor(grid, hide_index=True, width="stretch", key=f"ed_{club}", disabled=["Player"])

        out_rows = club_out[(club_out.status.fillna("Out") == "Out") | ~club_out.player.isin(res.Player)]
        with st.container(border=True, key="card_out"):
            st.markdown(f'<p class="iq-sec">Out ({len(out_rows)})</p>', unsafe_allow_html=True)
            if len(out_rows):
                st.dataframe(out_rows[["player", "reason", "status"]].fillna("–").rename(
                    columns={"player": "Player", "reason": "Reason", "status": "Status"}), hide_index=True, width="stretch")
                st.caption(f"API-Football, {club_out.as_of.dropna().max()}")
            else:
                st.caption("No absences reported.")

    # ---------------------------------------------------------- one player
    # a click on any cell of a row picks that player; the pick is kept when the click is undone
    cells = pick.selection.get("cells", []) if pick is not None else []
    if cells:
        st.session_state[f"pl_{club}"] = res.Player.iloc[int(cells[0][0])]
    pl = st.session_state.get(f"pl_{club}")
    if pl not in by_name.index:
        pl = res.Player.iloc[0]
    rd = feats[names.index(pl)]
    rr = float(by_name.loc[pl, "risk"])
    sd = drivers(rd)
    log_request("player", club=club, player=pl, risk=round(rr, 4))
    with right, st.container(border=True, key="card_player"):
        st.markdown(f'<div style="display:flex;align-items:center;gap:14px">{lamp(light(rr), 34)}'
                    f'<div><p class="iq-kpi">{pl}<b>{rr:.1%}</b></p></div></div>', unsafe_allow_html=True)
        rate, lo, hi, n = track_record(rr)
        st.caption(f"Risk of a muscle injury in the next 14 days. Similar scores in the past: {rate:.1%} injured "
                   f"(95% CI {lo:.1%}–{hi:.1%}, n = {n:,}; average {W.label.mean():.1%}).")
        top = sd.reindex(sd.abs().sort_values(ascending=False).index).head(8)[::-1]
        fig = go.Figure(go.Bar(x=top.values, y=[f"{LABELS[f]}: {fmt(f, rd[f])}" for f in top.index],
                               orientation="h", marker_color=[RED if v > 0 else GREEN for v in top.values],
                               hovertemplate="%{y}<br>%{x:+.3f}<extra></extra>"))
        fig.update_layout(height=330, margin=dict(l=0, r=10, t=34, b=0),
                          title=dict(text="Drivers (SHAP): red raises the risk, green lowers it", font=dict(size=14)),
                          paper_bgcolor="white", plot_bgcolor="white", font=dict(color=INK),
                          xaxis=dict(gridcolor="#eef2f7", zerolinecolor="#c9d3df"))
        st.plotly_chart(fig, width="stretch", key=f"shap_{club}_{pl}")
        st.markdown("**Suggested action**\n\n" + "\n".join(f"- {x}" for x in recommend(rr, sd)))
        plan = st.slider("Planned minutes, next 7 days", 0, 270, int(min(rd["min_7d"], 270)), step=15,
                         key=f"wi_{club}_{pl}")
        sim = dict(rd)
        sim["min_28d"] = max(rd["min_28d"] - rd["min_7d"] + plan, plan)
        sim["min_7d"] = plan
        sim["acr"] = sim["ewma_acwr"] = plan / (sim["min_28d"] / 4) if sim["min_28d"] > 0 else np.nan
        sim["bench_jump"] = int(plan >= 60 and (rd["min_28d"] - rd["min_7d"]) <= 15)
        new = float(scores([sim])[0])
        st.markdown(f"With this plan: **{new:.1%}** ({(new - rr) * 100:+.1f} points)")
        if plan != int(min(rd["min_7d"], 270)):
            log_request("what_if", club=club, player=pl, minutes=plan, scenario=round(new, 4))

    # ---------------------------------------------------------- weekly report
    with st.container(border=True, key="card_report"):
        st.markdown('<p class="iq-sec">Weekly report</p>', unsafe_allow_html=True)
        if st.button("Create report for the head coach", type="primary"):
            lines = []
            for p_ in res[res.light != "green"].head(5).Player:
                r_, risk_ = feats[names.index(p_)], float(by_name.loc[p_, "risk"])
                s_ = drivers(r_)
                pos = s_[s_ > 0].sort_values(ascending=False).head(3)
                lines.append(f"- **{p_}** ({light(risk_)}, {risk_:.1%}): "
                             + "; ".join(f"{LABELS[f]}: {fmt(f, r_[f])}" for f in pos.index)
                             + f". → {recommend(risk_, s_)[-1]}")
            nx = coming.iloc[0] if len(coming) else None
            text = (f"**{club}, week of {monday:%d %b %Y}** · next: "
                    + (f"{nx.date:%a %d %b} {'vs' if nx.home else 'at'} {nx.opponent}" if nx is not None else "–")
                    + f"\n\n{int((res.light == 'red').sum())} red, {int((res.light == 'yellow').sum())} yellow of "
                    f"{len(res)} available players ({n_out} out).\n\n" + "\n".join(lines)
                    + "\n\n_Statistical estimate; the decision stays with the staff._")
            if os.environ.get("ANTHROPIC_API_KEY"):  # optional: let an LLM phrase the same facts
                try:
                    import anthropic
                    msg = anthropic.Anthropic().messages.create(
                        model="claude-haiku-5-5", max_tokens=500,
                        messages=[{"role": "user", "content": "Rewrite as a weekly report for a head coach, max. 120 "
                                                              "words, plain English, no diagnoses, keep all numbers:\n"
                                                              + text}])
                    text = msg.content[0].text
                except Exception as ex:  # noqa: BLE001
                    st.warning(f"LLM unavailable ({type(ex).__name__}), showing the template.")
            log_request("report", club=club, week=str(week.date()))
            st.markdown(text)

# ------------------------------------------------------------------ model card
with tab_about:
    with st.container(border=True, key="card_model"):
        st.markdown('<p class="iq-sec">Model</p>', unsafe_allow_html=True)
        st.markdown("""
- **Data:** 12 seasons (2014/15–2025/26) of the Bundesliga, Premier League, La Liga, Serie A and Ligue 1, public
  Transfermarkt data. Running season from OpenLigaDB and API-Football, updated daily.
- **Target:** muscle injury in the next 14 days.
- **Model:** XGBoost, 32 features (load, injury history, fixtures, injured teammates, club), calibrated.
- **Testing:** choices on 2020/21–2024/25, test on 2025/26, Bundesliga only.
""")
        tm = M.get("test_metrics")
        if tm is not None:
            t = tm[["AUC", "AUC_lo", "AUC_hi", "PR_AUC", "lift_top10"]].copy()
            t["AUC (95% CI)"] = [f"{a:.3f} ({l:.3f}–{h:.3f})" for a, l, h in zip(t.AUC, t.AUC_lo, t.AUC_hi)]
            t["Top 10%"] = [f"{x:.1f}× average" for x in t.lift_top10]
            st.markdown("**Test season 2025/26** · 350 muscle injuries, 13,045 player-weeks")
            st.dataframe(t[["AUC (95% CI)", "PR_AUC", "Top 10%"]].rename(columns={"PR_AUC": "PR-AUC"}), width="stretch")
        st.markdown(f"Traffic light: yellow from {THR['yellow']:.1%}, red from {THR['red']:.1%}. Injured afterwards: "
                    f"red {LT.loc['red', 'rate']:.1%}, green {LT.loc['green', 'rate']:.1%}.")
    with st.container(border=True, key="card_limits"):
        st.markdown('<p class="iq-sec">Limits</p>', unsafe_allow_html=True)
        st.markdown("""
- Moderate signal: most red weeks end without an injury. A decision aid, not a diagnosis.
- Running season joined by name and date; injuries after Sep 2026 probably incomplete.
- No GPS, training or medical data.
- Labels miss minor injuries.
- Associations, not causes.
- Health data (GDPR): medical staff only, never for contracts or transfers.
- Retrain every season.
""")
