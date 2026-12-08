# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-18, week 12).
# H3 analysis (steering mask on the free path, collision mask on nearby obstacles) without region annotations,
# with per-image statistics of the saved masks (results/eval/<run>_masks.npz) of task 7x7 and task_b2bn, seeds 0-2:
#   spread    : spatial std / mean of one mask (0 = uniform)
#   corr_sc   : correlation of the steering and collision masks of the same image (1 = both look at the same place)
#   x_yaw     : correlation between the horizontal centre of mass of a mask and the true yaw rate (a mask that
#               follows the free path should move to the side of the turn)
#   obst_diff : mean collision-mask value on obstacle images minus on images without obstacles (label coll = 1 vs 0)
#   seed_corr : correlation of the mean mask maps of two seeds (1 = the same spatial pattern in every seed)
# Writes results/seeds/masks_seeds012.csv. Run from project/ with venv/bin/python.
import os
import numpy as np
import pandas as pd

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
E = os.path.join(PROJECT, 'results', 'eval')
rows, means = [], {}
for size, model in [('rb_g1', 'RB'), ('dwpw_g8', 'D+P')]:
    for suffix, variant in [('_task', 'task 7x7'), ('_taskb2bn', 'task_b2bn')]:
        for seed in (0, 1, 2):
            run = f'{size}{suffix}_seed{seed}'
            m = np.load(os.path.join(E, run + '_masks.npz'))['masks'].astype(np.float64)  # (N, 2, H, W)
            p = pd.read_csv(os.path.join(E, run + '_predictions.csv'))
            N, _, H, W = m.shape
            f = m.reshape(N, 2, -1)
            xs = np.tile(np.arange(W), H)
            obst = p.coll_true.values >= 0.5
            corr_sc = np.nanmean([np.corrcoef(f[i, 0], f[i, 1])[0, 1] for i in range(N)])
            for t, task in enumerate(['steering', 'collision']):
                x = f[:, t]
                com_x = (x * xs).sum(1) / x.sum(1) - (W - 1) / 2
                means[(model, variant, seed, task)] = x.mean(0)
                rows.append(dict(model=model, variant=variant, seed=seed, task=task, mean=x.mean(),
                                 spread=(x.std(1) / x.mean(1)).mean(), corr_sc=corr_sc,
                                 x_yaw=np.corrcoef(com_x, p.yaw_true)[0, 1],
                                 obst_diff=x[obst].mean() - x[~obst].mean()))
df = pd.DataFrame(rows)
seed_corr = {(mo, v, t): np.mean([np.corrcoef(means[(mo, v, a, t)], means[(mo, v, b, t)])[0, 1]
                                  for a, b in [(0, 1), (0, 2), (1, 2)]])
             for mo, v, _, t in means}
df['seed_corr'] = [seed_corr[(r.model, r.variant, r.task)] for r in df.itertuples()]
df.to_csv(os.path.join(PROJECT, 'results', 'seeds', 'masks_seeds012.csv'), index=False)
pd.set_option('display.width', 200)
print(df.round(3).to_string(index=False))
print(df.groupby(['model', 'variant', 'task'], sort=False)[['mean', 'spread', 'corr_sc', 'x_yaw', 'obst_diff', 'seed_corr']]
        .mean().round(3))
