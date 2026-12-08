# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-18).
# Prints the test RMSE and accuracy of every variant over seeds 0-2 (mean +- sample SD) from results/eval/<run>.json.
# Run from project/ with venv/bin/python.
import json, os
import numpy as np

E = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'results', 'eval')
print(f"{'run':<22}{'RMSE (seeds 0, 1, 2)':<28}{'mean +- SD':<18}{'accuracy % (seeds 0, 1, 2)':<30}mean +- SD")
for size in ('rb_g1', 'dwpw_g8'):
    for v in ('', '_se', '_task', '_taskb2bn'):
        r = [json.load(open(os.path.join(E, f'{size}{v}_seed{s}.json')))['overall'] for s in (0, 1, 2)]
        rm = np.array([x['rmse'] for x in r]); ac = 100 * np.array([x['accuracy'] for x in r])
        print(f"{size + v:<22}{', '.join(f'{x:.4f}' for x in rm):<28}{f'{rm.mean():.4f} +- {rm.std(ddof=1):.4f}':<18}"
              f"{', '.join(f'{x:.2f}' for x in ac):<30}{ac.mean():.2f} +- {ac.std(ddof=1):.2f}")
