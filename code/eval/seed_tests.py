# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-12-04).
# Reproduces results/discussion/seed_tests.csv, which was first computed interactively on 2026-11-18:
#   welch_p             : Welch's t-test of a variant against the baseline of the same base model (3 vs 3 seeds)
#   min_detectable_diff : (t_0.975 + t_0.80, df = 4) * sqrt(s_a^2/3 + s_b^2/3), i.e. the difference that a two-sided
#                         test at the 5 % level would detect with 80 % power, given the seed SDs of the two models
# and prints a 95 % bootstrap interval of the RMSE difference of two baseline seeds (seed 0 vs 1) over the test images,
# i.e. the spread caused by the finite test set alone.
# Run from project/ with venv/bin/python.
import os
import numpy as np
import pandas as pd
from scipy import stats

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
d = pd.read_csv(os.path.join(PROJECT, 'results', 'seeds', 'summary_seeds012.csv'))
k = stats.t.ppf(0.975, 4) + stats.t.ppf(0.80, 4)
rows = []
for model in ('RB', 'D+P'):
    for variant in ('SE', 'task 7x7', 'task_b2bn'):
        for metric in ('rmse', 'acc'):
            a = d[(d.model == model) & (d.variant == 'baseline')][metric].values
            b = d[(d.model == model) & (d.variant == variant)][metric].values
            rows.append(dict(model=model, variant=variant, metric=metric, diff=b.mean() - a.mean(),
                             welch_p=stats.ttest_ind(b, a, equal_var=False).pvalue,
                             min_detectable_diff=k * np.sqrt(a.var(ddof=1) / 3 + b.var(ddof=1) / 3)))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(os.path.join(PROJECT, 'results', 'discussion', 'seed_tests_reproduced.csv'), index=False)

rng = np.random.default_rng(0)
for size, model in (('rb_g1', 'RB'), ('dwpw_g8', 'D+P')):
    p0, p1 = (pd.read_csv(os.path.join(PROJECT, 'results', 'eval', f'{size}_seed{s}_predictions.csv')) for s in (0, 1))
    e0, e1 = ((p.yaw_pred - p.yaw_true).values ** 2 for p in (p0, p1))
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(e0), len(e0))
        diffs.append(np.sqrt(e1[i].mean()) - np.sqrt(e0[i].mean()))
    print(model, 'bootstrap 95 % interval of RMSE(seed 1) - RMSE(seed 0):', np.percentile(diffs, [2.5, 97.5]).round(4))
