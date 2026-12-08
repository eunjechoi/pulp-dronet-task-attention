# =====================================================================  [CEJ-PRJ-AI]
# AUTHOR / DESCRIPTION
#   Author      : Eunje Choi, Dept. of Electrical Engineering, POSTECH
#   Course      : EECE 651 Computational Intelligence, Fall 2026 - Term project
#   Date        : 2026. 10. 22. (attention options added 2026. 10. 27.)
#   Description : Evaluates a trained PULP-Dronet v3 model on the test set
#                 (overall and per acquisition condition) and reports its
#                 parameters, MACs and GPU latency.
#
# SOURCE / ATTRIBUTION
#   Uses (imports, not copied) the dataset classes, model and weight loader of
#   the official code: https://github.com/pulp-platform/pulp-dronet,
#   tiny-pulp-dronet-v3/, commit 98f15cfe2e9c34c3a546358e22e45b3b09f11a79,
#   Apache-2.0 License. Metrics follow custom_mse / custom_accuracy of utility.py,
#   but are averaged over images instead of over batches.
#
# CODE TAG
#   "[CEJ-PRJ-AI]": written by Claude Code (Anthropic, Claude Opus 5.5) at the
#                   author's request. The tag covers the whole file.
#
# USAGE (paths relative to project/)
#   venv/bin/python code/eval/evaluate.py --name rb_g1_seed0 \
#       --weights code/pulp-dronet/tiny-pulp-dronet-v3/training/rb_g1_seed0/rb_g1_seed0_100.pth \
#       --block_type ResBlock --depth_mult 1.0 --bypass True
#   Add --attention se|task for the variants in code/attention/model_attention.py.
#   Outputs: results/eval/<name>.json (metrics) and <name>_predictions.csv;
#            for --attention task also <name>_masks.npz (7x7 masks of every test image)
# =====================================================================

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torchinfo import summary
from torchvision import transforms

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
REPO = os.path.join(PROJECT, 'code', 'pulp-dronet', 'tiny-pulp-dronet-v3')
CONDITIONS = ['scenario', 'light', 'obstacles', 'path', 'height']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True, help='name of the output files')
    p.add_argument('--weights', required=True, help='path to the .pth file (relative to project/)')
    p.add_argument('--block_type', default='ResBlock', choices=['ResBlock', 'Depthwise', 'IRLB'])
    p.add_argument('--depth_mult', default=1.0, type=float)
    p.add_argument('--bypass', default='True', choices=['True', 'False'])
    p.add_argument('--attention', default='none', choices=['none', 'se', 'task', 'task_b2', 'task_b2bn'])
    p.add_argument('--se_reduction', default=None, type=int)
    p.add_argument('--mask_mode', default='sigmoid', choices=['sigmoid', 'residual', 'softmax'])
    p.add_argument('--data_path_testing', default=os.path.join(REPO, 'dataset', 'testing'))
    p.add_argument('--batch_size', default=32, type=int)
    p.add_argument('--workers', default=4, type=int)
    p.add_argument('--out_dir', default=os.path.join(PROJECT, 'results', 'eval'))
    return p.parse_args()


def metrics(df):
    # RMSE of the yaw rate and accuracy of the collision (threshold 0.5), per image
    rmse = float(np.sqrt(((df.yaw_pred - df.yaw_true) ** 2).mean()))
    acc = float(((df.coll_prob >= 0.5) == (df.coll_true >= 0.5)).mean())
    return {'n': len(df), 'rmse': rmse, 'accuracy': acc}


def main():
    args = parse_args()
    weights = os.path.abspath(os.path.join(PROJECT, args.weights))
    args.out_dir = os.path.abspath(args.out_dir)  # resolve before changing the working directory
    os.chdir(REPO)  # the official code imports NEMO from ./nemo-dory/nemo
    sys.path.insert(0, REPO)
    from classes import Dataset
    from utility import DronetDatasetV3, load_weights_into_network
    from model.dronet_v3 import ResBlock, Depthwise_Separable, Inverted_Linear_Bottleneck
    sys.path.insert(0, os.path.join(PROJECT, 'code', 'attention'))
    from model_attention import DronetAttention, DronetAttentionB2, DronetAttentionB2BN

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    block = {'ResBlock': ResBlock, 'Depthwise': Depthwise_Separable, 'IRLB': Inverted_Linear_Bottleneck}[args.block_type]
    if args.attention in ('task_b2', 'task_b2bn'):  # revised: masks after Block 2 (13x13), shared Block 3 per task (b2bn: task-specific BN)
        net = (DronetAttentionB2 if args.attention == 'task_b2' else DronetAttentionB2BN)(depth_mult=args.depth_mult, block_class=block, bypass=args.bypass == 'True',
                                mask_mode=args.mask_mode)
    else:
        net = DronetAttention(attention=args.attention, se_reduction=args.se_reduction, depth_mult=args.depth_mult,
                              block_class=block, bypass=args.bypass == 'True', mask_mode=args.mask_mode)  # 'none' = official network
    net = load_weights_into_network(weights, net, device).to(device).eval()
    stats = summary(net, input_size=(1, 1, 200, 200), verbose=0)

    # test set (same as testing.py) and the characteristics of each acquisition
    dataset = Dataset(args.data_path_testing)
    dataset.initialize_from_filesystem()
    chars = {os.path.normpath(a.images_dir_path): a.characteristics[0] for a in dataset.acquisitions}
    test_set = DronetDatasetV3(transform=transforms.Compose([transforms.CenterCrop(200), transforms.ToTensor()]),
                               dataset=dataset, selected_partition='test')
    loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    rows, masks = [], []
    with torch.no_grad():
        for images, labels, filenames in loader:
            yaw, coll = net(images.to(device))
            if args.attention in ('task', 'task_b2', 'task_b2bn'):
                masks.append(torch.cat(net.masks, dim=1).cpu().numpy())  # (batch, 2, 7, 7): steering, collision
            for f, l, y, c in zip(filenames, labels, yaw.cpu(), coll.cpu()):
                ch = chars[os.path.normpath(os.path.dirname(f))]
                rows.append({'filename': os.path.relpath(f, args.data_path_testing),
                             'yaw_true': float(l[0]), 'yaw_pred': float(y),
                             'coll_true': float(l[1]), 'coll_prob': float(c),
                             **{k: ch.get(k) for k in CONDITIONS}})
    df = pd.DataFrame(rows)

    # GPU latency for one image (batch size 1), after warm-up
    x = torch.rand(1, 1, 200, 200, device=device)
    with torch.no_grad():
        for _ in range(50):
            net(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(500):
            net(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) / 500 * 1000

    result = {'name': args.name, 'weights': args.weights, 'block_type': args.block_type,
              'depth_mult': args.depth_mult, 'bypass': args.bypass == 'True', 'attention': args.attention, 'mask_mode': args.mask_mode,
              'params': sum(p.numel() for p in net.parameters()),  # counts shared weights (task_b2bn) once; torchinfo counts them twice
              'macs': stats.total_mult_adds, 'gpu_latency_ms': latency_ms,
              'overall': metrics(df),
              'per_condition': {k: {str(v): metrics(g) for v, g in df.groupby(k)} for k in CONDITIONS}}

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, args.name + '.json'), 'w') as f:
        json.dump(result, f, indent=2)
    df.to_csv(os.path.join(args.out_dir, args.name + '_predictions.csv'), index=False, float_format='%.6f')
    if masks:
        np.savez_compressed(os.path.join(args.out_dir, args.name + '_masks.npz'),
                            masks=np.concatenate(masks), filenames=df.filename.to_numpy(dtype=str))

    o = result['overall']
    print(f"{args.name}: n={o['n']}, RMSE {o['rmse']:.4f}, accuracy {o['accuracy'] * 100:.2f} %, "
          f"params {result['params']:,}, MACs {result['macs']:,}, GPU latency {latency_ms:.3f} ms")
    for k in CONDITIONS:
        print(f"  {k}: " + ', '.join(f"{v} (n={m['n']}) RMSE {m['rmse']:.4f} acc {m['accuracy'] * 100:.1f} %"
                                     for v, m in result['per_condition'][k].items()))


if __name__ == '__main__':
    main()
