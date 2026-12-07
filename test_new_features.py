"""Tests the API-Football match statistics as extra features, with the same rule as every other data source.

A candidate is kept only if it raises both AUC and PR-AUC on the validation seasons and AUC in at least 4 of the 5
seasons. The test season is not touched. None of them passed.

    python3 test_new_features.py   -> ergebnisse/new_features_validation.csv
"""
import warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from features import CATEGORICAL, FINAL, PARAMS, VALIDATION_SEASONS

CANDIDATES = {  # seasons 2017/18 onwards
    "duels_28d": ["duels_28d"], "duels_7d": ["duels_7d"], "duels_p90_28d": ["duels_p90_28d"],
    "dribbles_28d": ["dribbles_28d"], "fouls_drawn_28d": ["fouls_drawn_28d"], "tackles_28d": ["tackles_28d"],
    "rating_28d": ["rating_28d"],
    "all physical actions": ["duels_28d", "duels_7d", "dribbles_28d", "fouls_drawn_28d", "tackles_28d"],
}

df = pd.read_csv("daten/player_weeks.csv", parse_dates=["week"])
df = df[df.label_known == 1]
for c in CATEGORICAL:
    df[c] = pd.Categorical(df[c], categories=sorted(df[c].dropna().unique()))


def validate(feats):
    ys, ps, per = [], [], []
    for s in VALIDATION_SEASONS:
        tr, va = df[df.season < s], df[df.season == s]
        p = lgb.LGBMClassifier(**PARAMS).fit(tr[feats], tr.label).predict_proba(va[feats])[:, 1]
        ys.append(va.label.values), ps.append(p), per.append(roc_auc_score(va.label, p))
    y, p = np.concatenate(ys), np.concatenate(ps)
    return roc_auc_score(y, p), average_precision_score(y, p), np.array(per)


base_auc, base_pr, base_per = validate(FINAL)
print(f"FINAL ({len(FINAL)} features): AUC {base_auc:.4f}  PR-AUC {base_pr:.4f}")
rows = []
for name, cols in CANDIDATES.items():
    cols = [c for c in cols if c in df]
    if not cols:
        continue
    auc, pr, per = validate(FINAL + cols)
    wins = int((per > base_per).sum())
    keep = auc > base_auc and pr > base_pr and wins >= 4
    rows.append(dict(candidate=name, auc=round(auc, 4), d_auc=round(auc - base_auc, 4), pr_auc=round(pr, 4),
                     d_pr=round(pr - base_pr, 4), seasons_better=f"{wins}/5", keep=keep))
    print(rows[-1])
pd.DataFrame(rows).to_csv("ergebnisse/new_features_validation.csv", index=False)
