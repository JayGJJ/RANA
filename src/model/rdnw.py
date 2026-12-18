"""RDNW: Role-Decoupled Neighbor Weighting."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import effective_k


class RDNW(nn.Module):
    """判别权重估计器（Discrimination Weighting Head）；补全侧由 CompletionWeightingHead 与 Candidate Projectors 负责。"""
    def __init__(self, dim, hidden=128, dropout=0.0, state_film=False, attn_temp=None):
        super().__init__()
        self.attn_temp = None if attn_temp is None else float(attn_temp)
        self.fuse = nn.Linear(dim * 2, hidden)
        self.ffn = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 2 * hidden),
                                 nn.GELU(), nn.Linear(2 * hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.ffn_dropout = nn.Dropout(dropout)
        self.label_q = nn.Linear(hidden, hidden)
        self.label_k = nn.Linear(hidden, hidden)
        # 每个状态一组 gamma、beta；零初始化不消耗随机数，初始映射为恒等。
        self.state_film = nn.Parameter(torch.zeros(3, 2 * hidden)) if state_film else None

    def joint(self, image, text, state=None):
        x = self.fuse(torch.cat((image, text), dim=-1))
        if self.state_film is not None:
            if state is None:
                raise ValueError("FiLM requires a modality state.")
            gamma, beta = self.state_film[state].chunk(2, dim=-1)
            x = x * (1 + gamma) + beta
        # 只正则化融合 FFN 的更新量，保留残差直连和标签权重的归一性。
        return self.norm(x + self.ffn_dropout(self.ffn(x)))

    def neighbor_weights(self, image, text, neighbor_image, neighbor_text, query_state=None):
        q = self.label_q(self.joint(image, text, query_state))[:, None]
        # i2i 和 t2t 的 key 都来自完整配对样本。
        k = self.label_k(self.joint(neighbor_image, neighbor_text, state=2))
        if self.attn_temp is None:
            scores = q @ k.transpose(1, 2) * q.size(-1) ** -0.5
        else:
            # 仅用方向比较邻居，固定温度控制软分布的尖锐程度。
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)
            scores = (q @ k.transpose(1, 2)) / self.attn_temp
        return scores.softmax(-1)

    def label_prompt(self, image, text, neighbor_image, neighbor_text, label_values, query_state=None):
        weights = self.neighbor_weights(image, text, neighbor_image, neighbor_text, query_state)
        # V 直接使用邻居类别嵌入；不做投影，也不额外叠加等权标签。
        return weights @ label_values, effective_k(weights.squeeze(1))
