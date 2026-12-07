"""Which model and which training data? Validation seasons 2020/21–2024/25, scored on Bundesliga weeks only.

Training data: Bundesliga only, or all five top leagues (Premier League, La Liga, Serie A, Ligue 1, Bundesliga;
same features, built with INJURYIQ_LEAGUES=L1,GB1,ES1,IT1,FR1 python3 build_player_weeks.py).
Models: LightGBM (our settings), CatBoost, XGBoost, logistic regression, and averages of their ranks.
The test season is not used here. Usage: python3 compare_models.py
"""
import warnings

warnings.filterwarnings("ignore")
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from features import CATEGORICAL, FINAL, PARAMS, VALIDATION_SEASONS
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def logreg(feats):  # as in train_evaluate.py
    num = [f for f in feats if f not in CATEGORICAL]
    cat = [f for f in feats if f in CATEGORICAL]
    pre = ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num)]
                            + ([("cat", OneHotEncoder(handle_unknown="ignore"), cat)] if cat else []))
    return make_pipeline(pre, LogisticRegression(class_weight="balanced", max_iter=3000, C=0.1))

df = pd.read_csv("daten/player_weeks_top5.csv", parse_dates=["week"])
df = df[df.label_known == 1]
for c in CATEGORICAL:
    df[c] = pd.Categorical(df[c], categories=sorted(df[c].dropna().unique()))
NUM = [f for f in FINAL if f not in CATEGORICAL]


def m_lgbm(big):
    p = dict(PARAMS, min_child_samples=2000) if big else PARAMS
    return lambda X, y: lgb.LGBMClassifier(**p).fit(X, y)


def m_cat(X, y):
    Xc = X.copy()
    for c in CATEGORICAL:
        Xc[c] = Xc[c].astype(object).fillna("missing").astype(str)
    return CatBoostClassifier(iterations=800, learning_rate=0.03, depth=5, l2_leaf_reg=10, verbose=0, random_seed=0,
                              thread_count=2, cat_features=CATEGORICAL).fit(Xc, y)


def m_xgb(X, y):
    return xgb.XGBClassifier(n_estimators=700, learning_rate=0.02, max_depth=3, min_child_weight=50, subsample=0.8,
                             colsample_bytree=0.5, reg_lambda=5, tree_method="hist", enable_categorical=True,
                             random_state=0, n_jobs=2).fit(X, y)


def m_lr(X, y):
    return logreg(FINAL).fit(X, y)


def predict(model, X):
    if isinstance(model, CatBoostClassifier):
        X = X.copy()
        for c in CATEGORICAL:
            X[c] = X[c].astype(object).fillna("missing").astype(str)
    return model.predict_proba(X)[:, 1]


SETUPS = {"LightGBM": m_lgbm(False), "CatBoost": m_cat, "XGBoost": m_xgb, "LogReg": m_lr}
preds = {}  # (training data, model) -> list of arrays per season
ys = []
for s in VALIDATION_SEASONS:
    va = df[(df.season == s) & (df.league == "L1")]
    ys.append(va.label.values)
    for data in ("Bundesliga", "Top-5"):
        tr = df[(df.season < s) & ((df.league == "L1") if data == "Bundesliga" else True)]
        for name, f in SETUPS.items():
            if data == "Top-5" and name == "LightGBM":
                for nm, ff in (("LightGBM", m_lgbm(False)), ("LightGBM (min_child 2000)", m_lgbm(True))):
                    preds.setdefault((data, nm), []).append(predict(ff(tr[FINAL], tr.label), va[FINAL]))
                continue
            preds.setdefault((data, name), []).append(predict(f(tr[FINAL], tr.label), va[FINAL]))
    print("season", s, "done", flush=True)


def rankavg(keys):
    return [np.mean([rankdata(preds[k][i]) / len(preds[k][i]) for k in keys], axis=0) for i in range(len(ys))]


for data in ("Bundesliga", "Top-5"):
    preds[(data, "Average LightGBM + LogReg")] = rankavg([(data, "LightGBM"), (data, "LogReg")])
    preds[(data, "Average LightGBM + CatBoost + LogReg")] = rankavg([(data, "LightGBM"), (data, "CatBoost"), (data, "LogReg")])

y = np.concatenate(ys)
base = ("Bundesliga", "LightGBM")
base_per = [roc_auc_score(ys[i], preds[base][i]) for i in range(len(ys))]
rows = []
for k, ps in preds.items():
    p = np.concatenate(ps)
    per = [roc_auc_score(ys[i], ps[i]) for i in range(len(ys))]
    rows.append(dict(training=k[0], model=k[1], auc=round(roc_auc_score(y, p), 4), pr_auc=round(average_precision_score(y, p), 4),
                     seasons_better_than_current=f"{sum(a > b for a, b in zip(per, base_per))}/5",
                     **{f"auc_{s}": round(a, 3) for s, a in zip(VALIDATION_SEASONS, per)}))
out = pd.DataFrame(rows).sort_values("auc", ascending=False)
out.to_csv("ergebnisse/model_comparison_validation.csv", index=False)
print(out.to_string(index=False))
