# =====================================================================  [CEJ-PRJ-AI]
# AUTHOR / DESCRIPTION
#   Author      : Eunje Choi, Dept. of Electrical Engineering, POSTECH
#   Course      : EECE 651 Computational Intelligence, Fall 2026 - Term project
#   Date        : 2026. 10. 27. (mask_mode added 2026. 11. 2.)
#   Description : PULP-Dronet v3 with attention on the last shared feature map.
#                 'se'   : squeeze-and-excitation channel attention [Hu 2018],
#                          shared by both tasks.
#                 'task' : task-specific spatial attention, simplified from
#                          MTAN [Liu 2019]: one 1x1 conv + sigmoid mask per task,
#                          and each head uses its own masked features.
#                          mask_mode 'sigmoid'  : F * m, m = sigmoid(conv(F))
#                                    'residual' : F * (1 + m), as in the residual
#                                                 attention network [Wang 2017]
#                                    'softmax'  : F * m, m = HW * softmax over the
#                                                 H*W positions (mean of m is 1)
#                 'none' : same as the official network.
#
# SOURCE / ATTRIBUTION
#   Subclasses (imports, not copies) dronet from model/dronet_v3.py of the
#   official code: https://github.com/pulp-platform/pulp-dronet,
#   tiny-pulp-dronet-v3/, commit 98f15cfe2e9c34c3a546358e22e45b3b09f11a79,
#   Apache-2.0 License. forward() follows the official forward().
#   [Hu 2018] J. Hu, L. Shen, G. Sun, "Squeeze-and-excitation networks," CVPR 2018.
#   [Liu 2019] S. Liu, E. Johns, A. J. Davison, "End-to-end multi-task learning
#              with attention," CVPR 2019.
#   [Wang 2017] F. Wang et al., "Residual attention network for image
#               classification," CVPR 2017.
#
# CODE TAG
#   "[CEJ-PRJ-AI]": written by Claude Code (Anthropic, Claude Opus 5.5) at the
#                   author's request. The tag covers the whole file.
# =====================================================================

import torch
import torch.nn as nn
from model.dronet_v3 import dronet, ResBlock


class SE(nn.Module):
    # global average pooling -> FC (C -> C/r) -> ReLU -> FC (C/r -> C) -> sigmoid -> channel scaling
    def __init__(self, channels, reduction):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):
        w = torch.sigmoid(self.fc2(torch.relu(self.fc1(x.mean(dim=(2, 3))))))
        return x * w[:, :, None, None]


class DronetAttention(dronet):
    def __init__(self, attention='none', se_reduction=None, depth_mult=1.0, block_class=ResBlock, bypass=True,
                 mask_mode='sigmoid'):
        super().__init__(depth_mult=depth_mult, block_class=block_class, nemo=False, bypass=bypass)
        self.attention = attention
        self.mask_mode = mask_mode
        if mask_mode not in ('sigmoid', 'residual', 'softmax'):
            raise ValueError(f'unknown mask_mode: {mask_mode}')
        channels = int(32 * depth_mult) * 4  # channels of the last feature map (7x7)
        if attention == 'se':
            self.se = SE(channels, se_reduction or (16 if channels >= 64 else 4))
        elif attention == 'task':
            self.mask_steer = nn.Conv2d(channels, 1, kernel_size=1)
            self.mask_coll = nn.Conv2d(channels, 1, kernel_size=1)
            # FC (C*49 -> 2) split into one FC (C*49 -> 1) per task: same number of weights
            fc_size = self.fc.in_features
            del self.fc
            self.fc_steer = nn.Linear(fc_size, 1, bias=False)
            self.fc_coll = nn.Linear(fc_size, 1, bias=False)
        elif attention != 'none':
            raise ValueError(f'unknown attention: {attention}')
        self.masks = None  # (steering mask, collision mask) of the last forward pass, for visualization

    def forward(self, input):
        out = self.relu1(self.bn1(self.first_conv(input)))
        out = self.pool(out)
        out = self.Block3(self.Block2(self.Block1(out)))
        if self.attention == 'task':
            m_steer, m_coll = self.mask(self.mask_steer(out)), self.mask(self.mask_coll(out))
            self.masks = (m_steer.detach(), m_coll.detach())
            out = self.dropout(out)
            if self.mask_mode == 'residual':
                m_steer, m_coll = 1 + m_steer, 1 + m_coll
            steer = self.fc_steer((out * m_steer).flatten(1))[:, 0]
            coll = self.sig(self.fc_coll((out * m_coll).flatten(1))[:, 0])
            return [steer, coll]
        if self.attention == 'se':
            out = self.se(out)
        out = self.fc(self.dropout(out).flatten(1))
        return [out[:, 0], self.sig(out[:, 1])]

    def mask(self, logits):
        # logits: (batch, 1, H, W) -> mask of the same shape
        if self.mask_mode == 'softmax':
            b, _, h, w = logits.shape
            return torch.softmax(logits.flatten(1), dim=1).view(b, 1, h, w) * (h * w)
        return torch.sigmoid(logits)


class DronetAttentionB2(DronetAttention):
    # Revised task attention (2026. 11. 9.): one mask per task on the 13x13 map after Block 2 (receptive field 79 px
    # instead of 175 px after Block 3); Block 3 (shared weights) then runs once per task on its masked features,
    # as in MTAN [Liu 2019] (shared weights, task attention on intermediate features).
    def __init__(self, depth_mult=1.0, block_class=ResBlock, bypass=True, mask_mode='sigmoid'):
        super().__init__('none', None, depth_mult, block_class, bypass, mask_mode)
        self.attention = 'task_b2'
        channels = int(32 * depth_mult) * 2  # channels after Block 2
        self.mask_steer = nn.Conv2d(channels, 1, kernel_size=1)
        self.mask_coll = nn.Conv2d(channels, 1, kernel_size=1)
        fc_size = self.fc.in_features  # one FC (C*49 -> 1) per task, as in DronetAttention
        del self.fc
        self.fc_steer = nn.Linear(fc_size, 1, bias=False)
        self.fc_coll = nn.Linear(fc_size, 1, bias=False)

    def forward(self, input):
        out = self.relu1(self.bn1(self.first_conv(input)))
        out = self.Block2(self.Block1(self.pool(out)))
        m_steer, m_coll = self.mask(self.mask_steer(out)), self.mask(self.mask_coll(out))
        self.masks = (m_steer.detach(), m_coll.detach())
        if self.mask_mode == 'residual':
            m_steer, m_coll = 1 + m_steer, 1 + m_coll
        f_steer = self.dropout(self.Block3(out * m_steer))
        f_coll = self.dropout(self.Block3(out * m_coll))
        steer = self.fc_steer(f_steer.flatten(1))[:, 0]
        coll = self.sig(self.fc_coll(f_coll.flatten(1))[:, 0])
        return [steer, coll]


class DronetAttentionB2BN(DronetAttentionB2):
    # Revised task attention with task-specific BN (2026. 11. 10.): as DronetAttentionB2, but the collision task runs
    # its own copy of Block 3 whose conv weights are the same Parameters as those of the steering Block 3; only the
    # BN layers (affine parameters and running statistics) are separate. Reason: the two masks scale the input of
    # Block 3 differently, so one set of BN running statistics (mixed over both tasks) does not fit either task at
    # test time (see results/diagnostics/bn_diag_taskb2.py). Task-specific BN with shared conv weights follows
    # Bilen and Vedaldi, "Universal representations", 2017.
    def __init__(self, depth_mult=1.0, block_class=ResBlock, bypass=True, mask_mode='sigmoid'):
        super().__init__(depth_mult, block_class, bypass, mask_mode)
        self.attention = 'task_b2bn'
        import copy  # imported here so that the earlier lines of this file keep their numbers (quoted on slide 6)
        self.Block3_coll = copy.deepcopy(self.Block3)
        for name, m in self.Block3.named_modules():
            if isinstance(m, nn.Conv2d):  # share the conv weights (no bias in these convs)
                self.Block3_coll.get_submodule(name).weight = m.weight

    def forward(self, input):
        out = self.relu1(self.bn1(self.first_conv(input)))
        out = self.Block2(self.Block1(self.pool(out)))
        m_steer, m_coll = self.mask(self.mask_steer(out)), self.mask(self.mask_coll(out))
        self.masks = (m_steer.detach(), m_coll.detach())
        if self.mask_mode == 'residual':
            m_steer, m_coll = 1 + m_steer, 1 + m_coll
        f_steer = self.dropout(self.Block3(out * m_steer))
        f_coll = self.dropout(self.Block3_coll(out * m_coll))
        steer = self.fc_steer(f_steer.flatten(1))[:, 0]
        coll = self.sig(self.fc_coll(f_coll.flatten(1))[:, 0])
        return [steer, coll]
