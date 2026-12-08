# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-18).
# Figures for the final slides (run from project/ with venv/bin/python):
#   fig4_training_curves.png : validation MSE and accuracy per epoch, task_b2 (shared BN) vs task_b2bn (per-output BN), seed 0
#   fig5_conditions.png      : difference to the baseline per test-condition group (mean +- SD over seeds 0-2)
#   fig6_masks.png           : learned masks of RB task 7x7 and task_b2bn, seeds 0-2, on two test images
#   fig7_where_baseline_looks.png : effective receptive field of the centre cell (Block 2, Block 3) and saliency of the
#                              two outputs on one test image (baseline RB, seed 0)
# Test images: PULP-Dronet v3 dataset (CC BY-NC-SA 4.0). Colours: categorical slots 1-3 of the dataviz reference palette
# (validated: lightness, chroma, colour-vision-deficiency separation); markers differ as a second cue.
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = os.path.dirname(os.path.abspath(__file__))
E = os.path.join(PROJECT, 'results', 'eval')
TEST = os.path.join(PROJECT, 'data', 'Dataset_PULP_Dronet_v3_testing')
plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#8a8a85', 'axes.labelcolor': '#333333',
                     'xtick.color': '#555555', 'ytick.color': '#555555'})
COL = {'SE': '#2a78d6', 'task 7x7': '#eb6834', 'task_b2bn': '#1baf7a', 'task_b2': '#8a8a85'}
MARK = {'SE': 'o', 'task 7x7': 's', 'task_b2bn': 'D'}
# Model names (user, 2026-12-01): Attention 7x7 (masks on the last map) and Attention 13x13 (after Block 2, BN per output)
LABEL = {'SE': 'SE', 'task 7x7': 'Attention 7×7', 'task_b2bn': 'Attention 13×13', 'task_b2': 'Attention 13×13, shared BN'}
CURVE = {'task_b2': 'shared BN (first version)', 'task_b2bn': 'BN per output (modified version)'}


def crop(path):
    im = Image.open(path); w, h = im.size
    return np.asarray(im.crop(((w - 200) // 2, (h - 200) // 2, (w - 200) // 2 + 200, (h - 200) // 2 + 200)))


def curve(stdout):
    rows, e, v = [], None, None
    for line in open(stdout).read().replace('\r', '\n').splitlines():
        if line.startswith('Epoch:'):
            e = int(line.split()[1].split('/')[0])
        elif line.startswith('Validation MSE'):
            p = line.split(); rows.append((e, float(p[2]), 100 * float(p[6])))
    return pd.DataFrame(rows, columns=['epoch', 'mse', 'acc'])


# ---- Fig. 4: training curves ---------------------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(9, 5.4), sharex=True, constrained_layout=True)
for i, (size, model) in enumerate([('rb_g1', 'Large'), ('dwpw_g8', 'Tiny')]):  # base models (user, 2026-12-01)
    for run, key in [(f'{size}_taskb2_seed0', 'task_b2'), (f'{size}_taskb2bn_seed0', 'task_b2bn')]:
        c = curve(os.path.join(PROJECT, 'results', 'attention', run + '_stdout.txt'))
        ax[i, 0].plot(c.epoch, c.mse, color=COL[key], lw=1.5, label=CURVE[key])
        ax[i, 1].plot(c.epoch, c.acc, color=COL[key], lw=1.5, label=CURVE[key])
    ax[i, 0].set_ylabel(f'{model}\nvalidation MSE')
    ax[i, 1].set_ylabel('validation accuracy (%)')
    for a in ax[i]:
        a.grid(axis='y', color='#e4e4e0', lw=0.8)
ax[1, 0].set_xlabel('epoch'); ax[1, 1].set_xlabel('epoch')
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='outside upper center', ncol=2)  # one legend for all four panels
fig.savefig(os.path.join(OUT, 'fig4_training_curves.png'), dpi=200)
print('fig4')

# ---- Fig. 5: per-condition differences -------------------------------------------------------------------------------
s = pd.read_csv(os.path.join(PROJECT, 'results', 'seeds', 'conditions_seeds012.csv'))
s = s[(s.variant != 'baseline') & (s.condition != 'all')]
groups = s[(s.model == 'RB') & (s.variant == 'SE')][['condition', 'value']].values.tolist()
names = [f'{c}: {v}' + (' m' if c == 'height' else '') for c, v in groups]
hard = {('light', 'normal'), ('obstacles', 'objects'), ('path', 'turns'), ('height', '0.5')}
y = np.arange(len(groups))[::-1]
fig, ax = plt.subplots(1, 4, figsize=(12.3, 4.5), sharey=True, constrained_layout=True)
for j, (model, metric, label) in enumerate([('RB', 'rmse', 'RB: Δ RMSE'), ('RB', 'acc', 'RB: Δ accuracy (pp)'),
                                            ('D+P', 'rmse', 'D+P: Δ RMSE'), ('D+P', 'acc', 'D+P: Δ accuracy (pp)')]):
    a = ax[j]
    for k, v in enumerate(['SE', 'task 7x7', 'task_b2bn']):
        g = s[(s.model == model) & (s.variant == v)].set_index(['condition', 'value']).loc[[tuple(x) for x in groups]]
        a.errorbar(g[f'd_{metric}'], y + (1 - k) * 0.22, xerr=g[f'd_{metric}_sd'], fmt=MARK[v], ms=5, color=COL[v],
                   ecolor=COL[v], elinewidth=1, capsize=0, label=LABEL[v])
    a.axvline(0, color='#555555', lw=1)
    for yy, gg in zip(y, groups):
        if tuple(gg) in hard:
            a.axhspan(yy - 0.45, yy + 0.45, color='#f1efe8', zorder=0)
    a.set_title(label, fontsize=11)
    a.grid(axis='x', color='#e4e4e0', lw=0.8)
    a.tick_params(labelsize=9.5)
ax[0].set_yticks(y); ax[0].set_yticklabels(names)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='outside lower center', ncol=3)
fig.savefig(os.path.join(OUT, 'fig5_conditions.png'), dpi=200)
print('fig5')

# ---- Fig. 6: masks of RB task 7x7 and task_b2bn, seeds 0-2, on two test images ------------------------------------------
names_ref = np.load(os.path.join(E, 'rb_g1_task_seed0_masks.npz'))['filenames']
sel = [(2055, 'person ahead'), (110, 'turn, no obstacle')]
runs = [(f'rb_g1_{s_}_seed{k}', f'{v}\nseed {k}') for s_, v in [('task', 'Attention 7×7'), ('taskb2bn', 'Attention 13×13')]
        for k in (0, 1, 2)]
fig, ax = plt.subplots(4, 6, figsize=(10.5, 7.4), constrained_layout=True)
for r, (run, lab) in enumerate(runs):
    m = np.load(os.path.join(E, run + '_masks.npz')); assert (m['filenames'] == names_ref).all()
    for j, (i, kind) in enumerate(sel):
        im = crop(os.path.join(TEST, names_ref[i]))
        for t, task in [(1, 'collision'), (0, 'steering')]:
            a = ax[2 * j + (1 - t), r]; a.imshow(im, cmap='gray', vmin=0, vmax=255); a.set_xticks([]); a.set_yticks([])
            mm = m['masks'][i, t].astype(np.float32)
            up = np.asarray(Image.fromarray(mm / mm.max()).resize((200, 200), Image.BILINEAR))
            hm = a.imshow(up, cmap='jet', alpha=0.45, vmin=0, vmax=1)
            if r == 0:
                a.set_ylabel(f'{kind}\n{task} mask', fontsize=10)
            if j == 0 and t == 1:
                a.set_title(lab, fontsize=10)
fig.colorbar(hm, ax=ax, shrink=0.5, label='mask value ÷ maximum in the image')
fig.savefig(os.path.join(OUT, 'fig6_masks.png'), dpi=200)
print('fig6')

# ---- Fig. 7: effective receptive field and saliency of the baseline (RB, seed 0) ---------------------------------------
import torch
REPO = os.path.join(PROJECT, 'code', 'pulp-dronet', 'tiny-pulp-dronet-v3')
cwd = os.getcwd(); os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(PROJECT, 'code', 'attention'))
from torchvision import transforms
from classes import Dataset
from utility import DronetDatasetV3, load_weights_into_network
from model.dronet_v3 import ResBlock
from model_attention import DronetAttention
dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
net = load_weights_into_network(os.path.join(REPO, 'training', 'rb_g1_seed0', 'rb_g1_seed0_100.pth'),
                                DronetAttention('none', None, 1.0, ResBlock, True), dev).to(dev).eval()
ds = Dataset('./dataset/testing/'); ds.initialize_from_filesystem()
test = DronetDatasetV3(transform=transforms.Compose([transforms.CenterCrop(200), transforms.ToTensor()]), dataset=ds,
                       selected_partition='test')
x = torch.stack([test[i][0] for i in range(64)]).to(dev).requires_grad_(True)  # first 64 test images (as the script)
x_2055 = test[2055][0][None].to(dev)
os.chdir(cwd)
b2 = net.Block2(net.Block1(net.pool(net.relu1(net.bn1(net.first_conv(x))))))
b3 = net.Block3(b2)
erf = []
for f in (b2, b3):
    c = f.shape[-1] // 2
    g = torch.autograd.grad(f[:, :, c, c].sum(), x, retain_graph=True)[0].abs().mean(0)[0].cpu().numpy()
    erf.append(g / g.max())
xi = x_2055
a2 = net.Block2(net.Block1(net.pool(net.relu1(net.bn1(net.first_conv(xi))))))
o = net.fc(net.Block3(a2).flatten(1))
sal = []
for k in (0, 1):
    g = torch.autograd.grad(o[0, k], a2, retain_graph=True)[0]
    s_ = (g * a2).abs().sum(1)[0].detach().cpu().numpy(); sal.append(s_ / s_.max())
img = crop(os.path.join(TEST, names_ref[2055]))
fig, ax = plt.subplots(1, 4, figsize=(12, 3.6), constrained_layout=True)
for a, (m, title, side) in zip(ax[:2], [(erf[0], 'center cell after Block 2', 68), (erf[1], 'center cell after Block 3', 146)]):
    a.imshow(m, cmap='viridis', vmin=0, vmax=1)
    lo = 100 - side / 2
    a.add_patch(plt.Rectangle((lo, lo), side, side, fill=False, ec='white', lw=1.5, ls='--'))
    a.set_title(f'{title}\n(90 % inside {side} px)', fontsize=10)
for a, (m, title) in zip(ax[2:], [(sal[0], 'yaw-rate output'), (sal[1], 'collision output')]):
    a.imshow(img, cmap='gray', vmin=0, vmax=255)
    up = np.asarray(Image.fromarray(m.astype(np.float32)).resize((200, 200), Image.BILINEAR))
    hm = a.imshow(up, cmap='jet', alpha=0.45, vmin=0, vmax=1)
    a.set_title(f'saliency: {title}', fontsize=10)
for a in ax:
    a.set_xticks([]); a.set_yticks([])
fig.savefig(os.path.join(OUT, 'fig7_where_baseline_looks.png'), dpi=200)
print('fig7, saliency correlation on this image:', np.corrcoef(sal[0].ravel(), sal[1].ravel())[0, 1])

# ---- Fig. 5, alternatives (2026-11-18, user: the per-group plot is hard to read) -----------------------------------------
#   (A) fig5_hard_vs_other.png : H2 directly - mean difference to the baseline over the 4 hardest groups vs. the other 11
#       groups, per seed, then mean +- SD over seeds; (B) fig5_heatmap.png : difference per group as a colored table
import json
HARD = [('light', 'normal'), ('obstacles', 'objects'), ('path', 'turns'), ('height', '0.5')]
VARS = [('_se', 'SE'), ('_task', 'task 7x7'), ('_taskb2bn', 'task_b2bn')]
rows = []
for size, model in [('rb_g1', 'RB'), ('dwpw_g8', 'D+P')]:
    for seed in (0, 1, 2):
        base = json.load(open(os.path.join(E, f'{size}_seed{seed}.json')))['per_condition']
        for suf, v in VARS:
            pc = json.load(open(os.path.join(E, f'{size}{suf}_seed{seed}.json')))['per_condition']
            for c, g in pc.items():
                for val, m in g.items():
                    rows.append(dict(model=model, variant=v, seed=seed, hard=(c, val) in HARD,
                                     d_rmse=m['rmse'] - base[c][val]['rmse'],
                                     d_acc=100 * (m['accuracy'] - base[c][val]['accuracy'])))
d = pd.DataFrame(rows)
per_seed = d.groupby(['model', 'variant', 'hard', 'seed'])[['d_rmse', 'd_acc']].mean().reset_index()
agg = per_seed.groupby(['model', 'variant', 'hard'])[['d_rmse', 'd_acc']].agg(['mean', 'std'])
# drawn at the size it has on slide 9 (10.7 x 3.13 in) and 300 dpi, so the text is not scaled down (2026-12-01)
fig, ax = plt.subplots(1, 4, figsize=(10.7, 3.13), constrained_layout=True)
xs = np.arange(3)
for j, (model, metric, title) in enumerate([('RB', 'd_rmse', 'Large: Δ RMSE'), ('RB', 'd_acc', 'Large: Δ accuracy (pp)'),
                                           ('D+P', 'd_rmse', 'Tiny: Δ RMSE'), ('D+P', 'd_acc', 'Tiny: Δ accuracy (pp)')]):
    a = ax[j]
    for k, (hard, lab, col) in enumerate([(True, '4 hardest groups', '#2a78d6'), (False, 'other 11 groups', '#b9b8b0')]):
        mu = [agg.loc[(model, v, hard), (metric, 'mean')] for _, v in VARS]
        sd = [agg.loc[(model, v, hard), (metric, 'std')] for _, v in VARS]
        a.bar(xs + (k - 0.5) * 0.36, mu, width=0.34, color=col, label=lab, yerr=sd, ecolor='#555555',
              error_kw={'elinewidth': 1, 'capsize': 3})
    a.axhline(0, color='#555555', lw=1)
    a.set_xticks(xs); a.set_xticklabels([LABEL[v].replace('Attention ', 'Attention\n') for _, v in VARS], fontsize=10)  # '+' dropped: no room at slide size
    a.tick_params(axis='y', labelsize=10)
    a.set_title(title, fontsize=12)
    a.grid(axis='y', color='#e4e4e0', lw=0.8); a.set_axisbelow(True)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc='outside lower center', ncol=2, fontsize=11)
fig.savefig(os.path.join(OUT, 'fig5_hard_vs_other.png'), dpi=300)
print('fig5 A'); print(agg.round(4))

s2 = pd.read_csv(os.path.join(PROJECT, 'results', 'seeds', 'conditions_seeds012.csv'))
s2 = s2[(s2.variant != 'baseline') & (s2.condition != 'all')]
SIZE = {'RB': 'Large', 'D+P': 'Tiny'}
cols = [(m, v) for m in ('RB', 'D+P') for v in ('SE', 'task 7x7', 'task_b2bn')]
fig, ax = plt.subplots(1, 2, figsize=(12.3, 5.0), constrained_layout=True)
for j, (metric, title, lim, fmt, sign) in enumerate([('d_rmse', 'Δ RMSE (blue: better)', 0.02, '{:+.3f}', -1),
                                                    ('d_acc', 'Δ accuracy, pp (blue: better)', 3.0, '{:+.1f}', 1)]):
    M = np.array([[s2[(s2.model == m) & (s2.variant == v) & (s2.condition == c) & (s2.value == val)][metric].iloc[0]
                   for m, v in cols] for c, val in groups])
    a = ax[j]
    a.imshow(sign * M, cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto')
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            a.text(c, r, fmt.format(M[r, c]), ha='center', va='center', fontsize=8.5,
                   color='white' if abs(M[r, c]) > 0.6 * lim else '#222222')
    a.set_xticks(range(6)); a.set_xticklabels([SIZE[m] + '\n+ ' + LABEL[v].replace('Attention ', 'Attention\n') for m, v in cols], fontsize=9)
    a.set_yticks(range(len(groups))); a.set_yticklabels(names if j == 0 else [], fontsize=9.5)
    for r, g in enumerate(groups):
        if tuple(g) in HARD:
            a.add_patch(plt.Rectangle((-0.5, r - 0.5), 6, 1, fill=False, ec='#222222', lw=1.5))
    a.set_title(title, fontsize=11)
    for sp in a.spines.values():
        sp.set_visible(False)
fig.savefig(os.path.join(OUT, 'fig5_heatmap.png'), dpi=200)
print('fig5 B')
