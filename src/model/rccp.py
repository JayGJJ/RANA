"""RCCP: Role-Conditioned Context Prompting."""

import torch
import torch.nn as nn

from .modules import _CrossModalAttention


class RCCP(_CrossModalAttention):
    """用两个角色 Query 直接提取每个邻居的上下文，输出端只做等权聚合。"""

    def __init__(self, dim=768, query_weighting="role"):
        super().__init__(dim)
        if query_weighting not in ("uniform", "role"):
            raise ValueError("rccp_query_weighting must be uniform or role.")
        self.query_weighting = query_weighting
        # [提示模态: 图/文, 角色: 补全/判别, D]。隔离额外随机数，保持对照组初值一致。
        self.role_queries = nn.Parameter(torch.empty(2, 2, dim))
        with torch.random.fork_rng(devices=[]):
            nn.init.uniform_(self.role_queries, -0.02, 0.02)

    def forward(self, images, texts, source_means, rec_weights, cls_weights):
        # source_means: [B, 2, K, D]，图像提示查询配对文本，文本提示查询配对图像。
        if self.query_weighting == "role":
            weights = torch.stack((rec_weights.detach(), cls_weights.detach()), dim=2)
            queries = self.role_queries + weights @ source_means
        else:
            queries = self.role_queries + source_means.mean(dim=2, keepdim=True)
        image_ctx = self._attend(queries[:, 0], images)
        text_ctx = self._attend(queries[:, 1], texts)
        return self._aggregate(image_ctx), self._aggregate(text_ctx)
