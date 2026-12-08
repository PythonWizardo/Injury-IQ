"""Third round: ideas for the existing data, tested with the same rule as everything before.

Training on the five top leagues (seasons before the one predicted), validation on Bundesliga weeks of 2020/21-2024/25.
A candidate is kept only if it raises both AUC and PR-AUC and the AUC in at least 4 of the 5 seasons, and if the
gain still holds on average when the model is trained with two other random seeds. The test season is not touched.

Candidates
- minutes played since the return from the last muscle injury
- muscle injuries per 1000 minutes played (career and last 365 days)
- more weight on recent seasons (drift)
- average of XGBoost and LightGBM
- monotone constraints (more past injuries never lowers the risk, ...)
- training without weeks followed by an "unknown injury" (possibly a muscle injury with a missing label)
- national-team minutes outside tournaments and rest in hours, once the API data are there (api_football.py)

    python3 test_ideas.py      -> ergebnisse/ideas_validation.csv   (about 1 hour)
    python3 test_ideas.py api  -> ergebnisse/ideas_validation_api.csv (only the API candidates)
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

from features import CATEGORICAL, FINAL, PARAMS, TOP5_FILE, VALIDATION_SEASONS, XGB_PARAMS
import extra_features

df = pd.read_csv(TOP5_FILE, parse_dates=["week"],
                 usecols=lambda c: c in set(FINAL) | {"player_id", "week", "season", "league", "label", "label_known"})
df = df.sort_values(["player_id", "week"]).reset_index(drop=True)

# ---------------------------------------------------------------- new features from the table itself
# min_7d of consecutive Mondays tile the calendar, so their running sum is the minutes played so far
df["cum_min"] = df.groupby("player_id").min_7d.cumsum()


def minutes_since(group, days_back):
    """Minutes played since a date given as 'days before this Monday': a column name or a number of days."""
    w = group.week.values.astype("datetime64[D]")
    c = group.cum_min.values
    d = group[days_back].values if isinstance(days_back, str) else np.full(len(group), float(days_back))
    out = np.full(len(group), np.nan)
    ok = ~np.isnan(d)
    if ok.any():
        start = w[ok] - d[ok].astype(int).astype("timedelta64[D]")
        k = np.searchsorted(w, start, side="right") - 1
        out[ok] = c[ok] - np.where(k >= 0, c[np.maximum(k, 0)], 0)
    return pd.Series(out, index=group.index)


df["min_since_muscle_return"] = df.groupby("player_id", group_keys=False).apply(
    lambda g: minutes_since(g, "days_since_muscle_return"))
df["min_365d"] = df.groupby("player_id", group_keys=False).apply(lambda g: minutes_since(g, 364))
df["muscle_per_1000min"] = df.muscle_career / (df.cum_min / 1000 + 1)
df["muscle_per_1000min_365d"] = df.muscle_365d / (df.min_365d / 1000 + 1)

# weeks followed by an "unknown injury" within 14 days (possible missing muscle labels)
inj = pd.read_csv("daten/verletzungen/player_injuries.csv", parse_dates=["from_date"])
unk = inj[inj.injury_reason.str.contains("unknown", case=False, na=False)][["player_id", "from_date"]].dropna()
unk = unk.sort_values("from_date")
m = pd.merge_asof(df[["player_id", "week"]].reset_index().sort_values("week"), unk, left_on="week",
                  right_on="from_date", by="player_id", direction="forward")
m["unknown_next14"] = (m.from_date - m.week).dt.days.between(0, 13)
df["unknown_next14"] = m.set_index("index").unknown_next14.reindex(df.index).fillna(False).values

# national-team minutes and rest in hours from API-Football (only if they have been downloaded)
extra = extra_features.build(df[["player_id", "week"]])
if extra is not None:
    df = extra_features.add_load(df.join(extra))
    print("API extras:", list(extra.columns))

df = df[df.label_known == 1].reset_index(drop=True)
for c in CATEGORICAL:
    df[c] = pd.Categorical(df[c], categories=sorted(df[c].dropna().unique()))

MONO_UP = ["muscle_365d", "muscle_career", "same_group_before", "days_missed_365d", "any_inj_365d",
           "games_lt72h_21d", "club_games_next_14d", "injured_teammates"]


def fit_xgb(X, y, w=None, mono=False, seed=0):
    p = dict(XGB_PARAMS, n_jobs=os.cpu_count(), random_state=seed)
    if mono:
        p["monotone_constraints"] = tuple(1 if f in MONO_UP else 0 for f in X.columns)
    return xgb.XGBClassifier(**p).fit(X, y, sample_weight=w)


def run(feats, weight=None, mono=False, blend=False, drop_unknown=False, seed=0):
    ys, ps, per = [], [], []
    for s in VALIDATION_SEASONS:
        tr = df[df.season < s]
        if drop_unknown:
            tr = tr[~(tr.unknown_next14 & (tr.label == 0))]
        va = df[(df.season == s) & (df.league == "L1")]
        w = None if weight is None else weight ** (s - 1 - tr.season.values)
        p = fit_xgb(tr[feats], tr.label, w, mono, seed).predict_proba(va[feats])[:, 1]
        if blend:
            q = lgb.LGBMClassifier(**PARAMS).fit(tr[feats], tr.label, sample_weight=w).predict_proba(va[feats])[:, 1]
            p = (p + q) / 2
        ys.append(va.label.values), ps.append(p), per.append(roc_auc_score(va.label, p))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return roc_auc_score(y, p), average_precision_score(y, p), np.array(per)


CANDIDATES = {
    "minutes since muscle-injury return": dict(feats=FINAL + ["min_since_muscle_return"]),
    "muscle injuries per 1000 min (career, 365 d)": dict(feats=FINAL + ["muscle_per_1000min", "muscle_per_1000min_365d"]),
    "recent seasons weighted (0.85 per year)": dict(feats=FINAL, weight=0.85),
    "recent seasons weighted (0.7 per year)": dict(feats=FINAL, weight=0.7),
    "average XGBoost + LightGBM": dict(feats=FINAL, blend=True),
    "monotone constraints": dict(feats=FINAL, mono=True),
    "training without unknown-injury weeks": dict(feats=FINAL, drop_unknown=True),
}
if len(sys.argv) > 1 and sys.argv[1] == "api":  # only the API candidates
    CANDIDATES = {}
if extra is not None:
    for name, (add, repl) in extra_features.CANDIDATES.items():
        feats = [repl.get(f, f) for f in FINAL] + add
        if all(c in df for c in feats):
            CANDIDATES[name] = dict(feats=feats)

base_auc, base_pr, base_per = run(FINAL)
print(f"current model: AUC {base_auc:.4f}  PR-AUC {base_pr:.4f}", flush=True)
rows = [dict(candidate="current model (XGBoost, 32 features)", auc=round(base_auc, 4), d_auc=0, pr_auc=round(base_pr, 4),
             d_pr=0, seasons_better="–", keep="–", **{f"auc_{s}": round(a, 3) for s, a in zip(VALIDATION_SEASONS, base_per)})]
kept = {}
for name, kw in CANDIDATES.items():
    auc, pr, per = run(**kw)
    wins = int((per > base_per).sum())
    keep = auc > base_auc and pr > base_pr and wins >= 4
    if keep:  # must also hold with two other random seeds, on average
        d = [(auc - base_auc, pr - base_pr)]
        for sd in (1, 2):
            b, c = run(FINAL, seed=sd), run(**kw, seed=sd)
            d.append((c[0] - b[0], c[1] - b[1]))
        keep = bool(np.mean([x[0] for x in d]) > 0 and np.mean([x[1] for x in d]) > 0)
        print(f"  {name}: seeds 0-2 d_auc {[round(x[0], 4) for x in d]}, d_pr {[round(x[1], 4) for x in d]}", flush=True)
    if keep:
        kept[name] = kw
    rows.append(dict(candidate=name, auc=round(auc, 4), d_auc=round(auc - base_auc, 4), pr_auc=round(pr, 4),
                     d_pr=round(pr - base_pr, 4), seasons_better=f"{wins}/5", keep=keep,
                     **{f"auc_{s}": round(a, 3) for s, a in zip(VALIDATION_SEASONS, per)}))
    print(rows[-1], flush=True)

if len(kept) > 1:  # everything that passed, together
    combo = dict(feats=list(dict.fromkeys(f for kw in kept.values() for f in kw.get("feats", FINAL))))
    for kw in kept.values():
        combo.update({k: v for k, v in kw.items() if k != "feats"})
    auc, pr, per = run(**combo)
    wins = int((per > base_per).sum())
    rows.append(dict(candidate="all kept together", auc=round(auc, 4), d_auc=round(auc - base_auc, 4),
                     pr_auc=round(pr, 4), d_pr=round(pr - base_pr, 4), seasons_better=f"{wins}/5",
                     keep=auc > base_auc and pr > base_pr and wins >= 4,
                     **{f"auc_{s}": round(a, 3) for s, a in zip(VALIDATION_SEASONS, per)}))
    print(rows[-1])
OUT = "ergebnisse/ideas_validation_api.csv" if len(sys.argv) > 1 else "ergebnisse/ideas_validation.csv"
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows).to_string(index=False))
