# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-18, week 12).
# H2 analysis: per test condition (dataset metadata: scenario, light, obstacles, path, height), the RMSE and accuracy
# of every variant (seeds 0-2) and its difference to the baseline of the same size and seed.
# Reads results/eval/<run>.json (written by evaluate.py); writes results/seeds/conditions_seeds012.csv.
# Run from project/ with venv/bin/python.
import json, os
import numpy as np
import pandas as pd

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SIZES = [('rb_g1', 'RB'), ('dwpw_g8', 'D+P')]
VARIANTS = [('', 'baseline'), ('_se', 'SE'), ('_task', 'task 7x7'), ('_taskb2bn', 'task_b2bn')]

rows = []
for size, model in SIZES:
    for suffix, variant in VARIANTS:
        for seed in (0, 1, 2):
            d = json.load(open(os.path.join(PROJECT, 'results', 'eval', f'{size}{suffix}_seed{seed}.json')))
            groups = {('all', 'all'): d['overall']}
            groups.update({(k, v): m for k, g in d['per_condition'].items() for v, m in g.items()})
            for (cond, value), m in groups.items():
                rows.append(dict(model=model, variant=variant, seed=seed, condition=cond, value=value, n=m['n'],
                                 rmse=m['rmse'], acc=100 * m['accuracy']))
df = pd.DataFrame(rows)
key = ['model', 'condition', 'value', 'seed']
base = df[df.variant == 'baseline'].set_index(key)[['rmse', 'acc']]
df = df.join(base, on=key, rsuffix='_base')
df['d_rmse'], df['d_acc'] = df.rmse - df.rmse_base, df.acc - df.acc_base

summary = (df.groupby(['model', 'variant', 'condition', 'value'], sort=False)
             .agg(n=('n', 'first'), rmse=('rmse', 'mean'), acc=('acc', 'mean'),
                  d_rmse=('d_rmse', 'mean'), d_rmse_sd=('d_rmse', 'std'),
                  d_acc=('d_acc', 'mean'), d_acc_sd=('d_acc', 'std'),
                  rmse_better_seeds=('d_rmse', lambda x: int((x < 0).sum())),
                  acc_better_seeds=('d_acc', lambda x: int((x > 0).sum())))
             .reset_index())
summary.to_csv(os.path.join(PROJECT, 'results', 'seeds', 'conditions_seeds012.csv'), index=False)
pd.set_option('display.width', 250, 'display.max_rows', 500)
print(summary.round(4).to_string(index=False))
