# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-12-08).
# Numbers for the description of Fig. 6 of the final report: correlation of the masks of two seeds on the two test
# images of the figure (index 2055: person ahead, index 110: turn without obstacles), for both masks of the Large
# Attention 7x7 (task) and Attention 13x13 (task_b2bn) models, seeds 0-2.
# Reads results/eval/rb_g1_<variant>_seed<k>_masks.npz (written by evaluate.py). Run from project/ with venv/bin/python.
import os
import numpy as np

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
E = os.path.join(PROJECT, 'results', 'eval')
IMAGES = [(2055, 'person ahead'), (110, 'turn, no obstacle')]
MASKS = [(1, 'collision'), (0, 'steering')]
PAIRS = [(0, 1), (0, 2), (1, 2)]

names_ref = np.load(os.path.join(E, 'rb_g1_task_seed0_masks.npz'))['filenames']
for variant, label in [('task', 'Attention 7x7'), ('taskb2bn', 'Attention 13x13')]:
    runs = [np.load(os.path.join(E, f'rb_g1_{variant}_seed{k}_masks.npz')) for k in (0, 1, 2)]
    assert all((r['filenames'] == names_ref).all() for r in runs)
    masks = [r['masks'].astype(np.float32) for r in runs]
    corrs = []
    for i, image in IMAGES:
        for t, mask in MASKS:
            c = [np.corrcoef(masks[a][i, t].ravel(), masks[b][i, t].ravel())[0, 1] for a, b in PAIRS]
            corrs += c
            print(f'{label:16s} {image:18s} {mask:9s} seeds 0-1, 0-2, 1-2: ' + ', '.join(f'{x:.2f}' for x in c))
    print(f'{label}: range {min(corrs):.2f} to {max(corrs):.2f}\n')
