# Task-specific attention for PULP-Dronet v3

Course project of EECE 651 Computational Intelligence (Fall 2026, POSTECH), by Eunje Choi.

The project reproduces PULP-Dronet v3 and Tiny-PULP-Dronet v3 of Lamberti et al. [1] with their official code [2] and
adds three attention variants to both networks:

- `se`: squeeze-and-excitation on the last 7×7 feature map, shared by the two outputs;
- `task` (Attention 7×7): one spatial sigmoid mask per output (yaw rate, collision) on the last 7×7 feature map;
- `task_b2bn` (Attention 13×13): one spatial mask per output on the 13×13 map after Block 2; Block 3 runs once per
  output with shared convolution weights and one set of batch normalization (BN) layers per output.

Main result (testing set of the dataset [3], 3,071 images, seeds 0–2, mean ± SD): no variant improves the baseline.

| Model | RMSE of the yaw rate | Collision accuracy (%) |
|---|---|---|
| Large (PULP-Dronet v3, γ = 1), baseline | 0.3433 ± 0.0030 | 84.78 ± 0.62 |
| Large + SE | 0.3422 ± 0.0022 | 84.76 ± 0.63 |
| Large + Attention 7×7 | 0.3434 ± 0.0029 | 85.02 ± 1.28 |
| Large + Attention 13×13 | 0.3516 ± 0.0029 | 84.06 ± 0.36 |
| Tiny (Tiny-PULP-Dronet v3, γ = 8), baseline | 0.3797 ± 0.0021 | 78.54 ± 0.38 |
| Tiny + SE | 0.3808 ± 0.0013 | 78.91 ± 0.50 |
| Tiny + Attention 7×7 | 0.3784 ± 0.0016 | 78.24 ± 0.68 |
| Tiny + Attention 13×13 | 0.3784 ± 0.0022 | 77.79 ± 0.97 |

## AI assistance

All code in this repository was written with the assistance of Claude Code (Anthropic, Claude Opus 5.5) at the
author's request. Each file carries the tag `[CEJ-PRJ-AI]` in its header; in the official `training.py`, the tag marks
each changed line (see `code/training_py_modifications.patch`).

## Contents

Paths are relative to the repository root, which plays the role of the project folder in all scripts.

| File | Purpose |
|---|---|
| `code/training_py_modifications.patch` | changes to the official `tiny-pulp-dronet-v3/training.py`: `--attention`, `--mask_mode`, `--se_reduction` and `--seed` options, default test path set to the separate testing set (before, the training set was used when `--data_path_testing` was not given), pandas 2 compatibility |
| `code/attention/model_attention.py` | SE, Attention 7×7, Attention 13×13 (first version with shared BN, and BN per output) |
| `code/eval/evaluate.py` | test metrics overall and per condition, parameters, MAC, GPU latency, masks |
| `code/eval/summarize_seeds.py` | mean ± SD over seeds 0–2 |
| `code/eval/seed_tests.py` | Welch's t-test, smallest detectable difference, bootstrap interval |
| `code/eval/analyze_conditions.py` | results per test-condition group |
| `code/eval/analyze_masks.py` | mask statistics |
| `code/eval/fig6_mask_seed_corr.py` | correlation of the masks of two seeds on the two images of Fig. 6 of the report |
| `code/eval/verify_discussion.py` | effective receptive field, saliency of the baselines, mask ablation |
| `results/diagnostics/bn_diag_taskb2.py` | re-estimation of the BN running statistics of Block 3 (first version of Attention 13×13) |
| `code/run_*.sh` | training and evaluation runs |
| `final/figure/make_figures.py` | figures of the final presentation |
| `requirements.txt` | Python packages (Python 3.12.3, PyTorch 2.14.1 with CUDA 13.0) |

The dataset and the trained weights are not included.

## Setup

```bash
git clone https://github.com/eunjechoi/pulp-dronet-task-attention.git
cd pulp-dronet-task-attention

# official code at the commit used in this project, with the changes to training.py
git clone https://github.com/pulp-platform/pulp-dronet.git code/pulp-dronet
git -C code/pulp-dronet checkout 98f15cf
git -C code/pulp-dronet apply ../training_py_modifications.patch

# Python environment (the scripts call venv/bin/python)
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt

# dataset [3]: download the training and testing sets from https://zenodo.org/records/13348430, unpack them to
# data/Dataset_PULP_Dronet_v3_training and data/Dataset_PULP_Dronet_v3_testing, and link them into the official code
ln -s ../../../../data/Dataset_PULP_Dronet_v3_training code/pulp-dronet/tiny-pulp-dronet-v3/dataset/training
ln -s ../../../../data/Dataset_PULP_Dronet_v3_testing code/pulp-dronet/tiny-pulp-dronet-v3/dataset/testing
```

## Runs

Run all commands from the repository root. Training writes the weights to
`code/pulp-dronet/tiny-pulp-dronet-v3/training/<run>/`, and evaluation writes to `results/eval/`.

```bash
# baselines, seed 0 (official training script with the patch)
(cd code/pulp-dronet/tiny-pulp-dronet-v3 && ../../../venv/bin/python training.py --gpu=0 --model_name=rb_g1_seed0 \
    --block_type=ResBlock --depth_mult=1.0 --bypass=True --seed=0 --data_path_testing=./dataset/testing/)
(cd code/pulp-dronet/tiny-pulp-dronet-v3 && ../../../venv/bin/python training.py --gpu=0 --model_name=dwpw_g8_seed0 \
    --block_type=Depthwise --depth_mult=0.125 --bypass=False --seed=0 --data_path_testing=./dataset/testing/)

# variants, seed 0, and all models with seeds 1 and 2 (each script trains, then evaluates)
bash code/run_attention_seed0.sh      # SE and Attention 7x7
bash code/run_taskb2bn_seed0.sh       # Attention 13x13
bash code/run_seeds_1_2.sh            # 16 runs, one after the other

# analysis
venv/bin/python code/eval/summarize_seeds.py
venv/bin/python code/eval/seed_tests.py
venv/bin/python code/eval/analyze_conditions.py
venv/bin/python code/eval/analyze_masks.py
venv/bin/python code/eval/fig6_mask_seed_corr.py
venv/bin/python code/eval/verify_discussion.py
```

`code/run_taskb2_seed0.sh` (first version of Attention 13×13), `results/diagnostics/bn_diag_taskb2.py` and
`code/run_maskmode_seed0.sh` (residual and softmax masks) reproduce the intermediate experiments of the project.
One training run of 100 epochs took 1.4 to 1.6 hours on an NVIDIA GeForce RTX 5070.

## Licenses

- Code in this repository: Apache License 2.0 (`LICENSE`), the license of the official code [2], which this code
  imports and modifies (`training.py`).
- Dataset [3]: CC BY-NC-SA 4.0; it is not redistributed here.

## References

[1] L. Lamberti, L. Bellone, L. Macan, E. Natalizio, F. Conti, D. Palossi, and L. Benini, "Distilling tiny and
ultrafast deep neural networks for autonomous navigation on nano-UAVs," IEEE Internet of Things Journal, vol. 11,
no. 20, pp. 33269–33281, Oct. 2024, doi: 10.1109/JIOT.2024.3431913.

[2] PULP-Dronet official code, https://github.com/pulp-platform/pulp-dronet (commit 98f15cf).

[3] L. Lamberti, L. Bellone, and M. Barciś, PULP-Dronet v3 dataset, version 1.0.0, Zenodo, 2024,
https://zenodo.org/records/13348430.
