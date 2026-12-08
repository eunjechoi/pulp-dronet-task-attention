# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-18, week 12).
# Experiments for the discussion of the final talk (no training; trained weights of seeds 0-2, test set):
#   ablation : test-time changes of the learned masks (task 7x7 and task_b2bn, sigmoid)
#              orig    - as trained
#              flat    - each mask replaced by its own spatial mean (same scale, no location)
#              swap    - the two tasks exchange their spatial patterns; each keeps its own per-image mean
#              other   - each image uses the masks of another test image (rescaled to its own per-image mean)
#   saliency : baseline networks; |gradient x activation| summed over channels on the 13x13 map after Block 2 for the
#              yaw output and for the collision logit; per-image correlation between the two maps, and as a
#              reference the correlation between the maps of two different images for the same output
#   erf      : effective receptive field of the centre cell after Block 2 and Block 3 (baseline): side of the centred
#              square that holds 90 % of the mean |d cell / d input| (theoretical: 79 and 175 px)
# Writes results/discussion/*.csv. Run from project/ with venv/bin/python.
import os, sys
import numpy as np
import pandas as pd
import torch

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REPO = os.path.join(PROJECT, 'code', 'pulp-dronet', 'tiny-pulp-dronet-v3')
OUT = os.path.join(PROJECT, 'results', 'discussion')
os.makedirs(OUT, exist_ok=True)
os.chdir(REPO); sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(PROJECT, 'code', 'attention'))
from torchvision import transforms
from classes import Dataset
from utility import DronetDatasetV3, load_weights_into_network
from model.dronet_v3 import ResBlock, Depthwise_Separable
from model_attention import DronetAttention, DronetAttentionB2BN

dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0)
ds = Dataset('./dataset/testing/'); ds.initialize_from_filesystem()
test = torch.utils.data.DataLoader(
    DronetDatasetV3(transform=transforms.Compose([transforms.CenterCrop(200), transforms.ToTensor()]), dataset=ds,
                    selected_partition='test'), batch_size=64, shuffle=False, num_workers=4)
SIZES = [('rb_g1', 'RB', ResBlock, 1.0, True), ('dwpw_g8', 'D+P', Depthwise_Separable, 0.125, False)]


def load(name, net):
    w = os.path.join(REPO, 'training', name, name + '_100.pth')
    return load_weights_into_network(w, net, dev).to(dev).eval()


def change(ms, mc, mode, perm):
    if mode == 'orig':
        return ms, mc
    mean = lambda m: m.mean(dim=(2, 3), keepdim=True)
    if mode == 'flat':
        return mean(ms).expand_as(ms), mean(mc).expand_as(mc)
    if mode == 'swap':
        return mc / mean(mc) * mean(ms), ms / mean(ms) * mean(mc)
    if mode == 'other':
        return ms[perm] / mean(ms[perm]) * mean(ms), mc[perm] / mean(mc[perm]) * mean(mc)


def forward(net, x, mode, perm):
    out = net.pool(net.relu1(net.bn1(net.first_conv(x))))
    if isinstance(net, DronetAttentionB2BN):
        out = net.Block2(net.Block1(out))
        ms, mc = change(net.mask(net.mask_steer(out)), net.mask(net.mask_coll(out)), mode, perm)
        fs, fc = net.Block3(out * ms), net.Block3_coll(out * mc)
    else:
        out = net.Block3(net.Block2(net.Block1(out)))
        ms, mc = change(net.mask(net.mask_steer(out)), net.mask(net.mask_coll(out)), mode, perm)
        fs, fc = out * ms, out * mc
    return net.fc_steer(fs.flatten(1))[:, 0], net.sig(net.fc_coll(fc.flatten(1))[:, 0])


# ---- ablation ----------------------------------------------------------------------------------------------------
rows = []
with torch.no_grad():
    for size, model, block, dm, bp in SIZES:
        for suffix, variant in [('_task', 'task 7x7'), ('_taskb2bn', 'task_b2bn')]:
            for seed in (0, 1, 2):
                name = f'{size}{suffix}_seed{seed}'
                net = (load(name, DronetAttentionB2BN(depth_mult=dm, block_class=block, bypass=bp))
                       if suffix == '_taskb2bn' else
                       load(name, DronetAttention('task', None, dm, block, bp)))
                for mode in ('orig', 'flat', 'swap', 'other'):
                    g = torch.Generator().manual_seed(seed)
                    ys, yt, cs, ct = [], [], [], []
                    for x, l, _ in test:
                        perm = torch.randperm(len(x), generator=g).to(dev)
                        y, c = forward(net, x.to(dev), mode, perm)
                        ys.append(y.cpu()); cs.append(c.cpu()); yt.append(l[:, 0]); ct.append(l[:, 1])
                    ys, yt, cs, ct = map(torch.cat, (ys, yt, cs, ct))
                    rows.append(dict(model=model, variant=variant, seed=seed, mode=mode,
                                     rmse=float(((ys - yt) ** 2).mean().sqrt()),
                                     acc=100 * float(((cs >= 0.5) == (ct >= 0.5)).float().mean())))
                print(rows[-4:])
abl = pd.DataFrame(rows)
abl.to_csv(os.path.join(OUT, 'mask_ablation.csv'), index=False)

# ---- saliency of the baseline (which regions each output uses) and effective receptive field --------------------------
sal_rows, erf_rows = [], []
for size, model, block, dm, bp in SIZES:
    for seed in (0, 1, 2):
        net = load(f'{size}_seed{seed}', DronetAttention('none', None, dm, block, bp))
        maps_s, maps_c = [], []
        for x, _, _ in test:
            x = x.to(dev)
            a = net.Block2(net.Block1(net.pool(net.relu1(net.bn1(net.first_conv(x))))))
            a.retain_grad()
            o = net.fc(net.Block3(a).flatten(1))  # eval mode: dropout off; o[:, 1] = collision logit
            gs = torch.autograd.grad(o[:, 0].sum(), a, retain_graph=True)[0]
            gc = torch.autograd.grad(o[:, 1].sum(), a)[0]
            maps_s.append((gs * a).abs().sum(1).flatten(1).detach().cpu())
            maps_c.append((gc * a).abs().sum(1).flatten(1).detach().cpu())
        S, C = torch.cat(maps_s).numpy(), torch.cat(maps_c).numpy()
        z = lambda M: (M - M.mean(1, keepdims=True)) / M.std(1, keepdims=True)
        same = (z(S) * z(C)).mean(1)                          # same image, steering vs collision
        rng = np.random.default_rng(seed); p = rng.permutation(len(S))
        other_s = (z(S) * z(S[p])).mean(1)                   # steering maps of two different images
        other_c = (z(C) * z(C[p])).mean(1)
        sal_rows.append(dict(model=model, seed=seed, corr_steer_coll_same_image=same.mean(),
                             corr_steer_two_images=other_s.mean(), corr_coll_two_images=other_c.mean()))
        print(sal_rows[-1])
        # effective receptive field of the centre cell (seed 0 only)
        if seed == 0:
            x = next(iter(test))[0].to(dev).requires_grad_(True)
            b2 = net.Block2(net.Block1(net.pool(net.relu1(net.bn1(net.first_conv(x))))))
            b3 = net.Block3(b2)
            for layer, fmap, theory in (('Block 2 (13x13)', b2, 79), ('Block 3 (7x7)', b3, 175)):
                c = fmap.shape[-1] // 2
                g = torch.autograd.grad(fmap[:, :, c, c].sum(), x, retain_graph=True)[0].abs().mean(0)[0].cpu().numpy()
                tot = g.sum(); side = None
                for s in range(1, 201):
                    lo, hi = max(100 - (s + 1) // 2, 0), min(100 + s // 2, 200)
                    if g[lo:hi, lo:hi].sum() >= 0.9 * tot:
                        side = hi - lo; break
                erf_rows.append(dict(model=model, layer=layer, theoretical_px=theory, side_90pct_px=side))
                print(erf_rows[-1])
pd.DataFrame(sal_rows).to_csv(os.path.join(OUT, 'baseline_saliency.csv'), index=False)
pd.DataFrame(erf_rows).to_csv(os.path.join(OUT, 'effective_receptive_field.csv'), index=False)
pd.set_option('display.width', 200)
print(abl.pivot_table(index=['model', 'variant', 'mode'], values=['rmse', 'acc'], aggfunc=['mean', 'std']).round(4))
