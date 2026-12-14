"""Model vs. the best simple rule on the test season (after all choices were made).

At the mid-term our model only tied the rule "at least two muscle injuries in the last 365 days" at the top.
Here both flag the same share of player-weeks; the interval comes from 500 bootstrap resamples of players.

    python3 compare_rule.py      -> ergebnisse/rule_vs_model_test.csv   (needs train_evaluate.py first)
"""
import numpy as np
import pandas as pd

d = pd.read_csv("ergebnisse/test_predictions.csv")
y = d.label.values
rule = (d.muscle_365d >= 2).values
share = rule.mean()


def flagged(p):
    return (p >= np.quantile(p, 1 - share)).values


rows = []
for name, flag in [("Rule: at least 2 muscle injuries in 365 days", rule),
                   ("LightGBM mid-term, same share flagged", flagged(d["p_LightGBM mid-term"])),
                   ("XGBoost final, same share flagged", flagged(d["p_XGBoost final"]))]:
    rows.append(dict(flag=name, flagged=round(flag.mean(), 3), injured=round(y[flag].mean(), 4),
                     share_of_injuries=round(y[flag].sum() / y.sum(), 3)))

final = flagged(d["p_XGBoost final"])
rng = np.random.default_rng(0)
by_player = [np.flatnonzero(d.player_id.values == p) for p in d.player_id.unique()]
diffs = []
for _ in range(500):
    s = np.concatenate([by_player[i] for i in rng.integers(0, len(by_player), len(by_player))])
    diffs.append(y[s][final[s]].mean() - y[s][rule[s]].mean())
lo, hi = np.percentile(diffs, [2.5, 97.5])
out = pd.DataFrame(rows)
out.to_csv("ergebnisse/rule_vs_model_test.csv", index=False)
print(out.to_string(index=False))
print(f"final model minus rule: {y[final].mean() - y[rule].mean():+.3f} (95% CI {lo:+.3f} to {hi:+.3f})")
