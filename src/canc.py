"""CANC: Cross-Modal Consistency-Aware Neighborhood Construction."""
from numbers import Integral

import numpy as np


class CANC:
    coarse_k = 19

    def __init__(self, k):
        if isinstance(k, bool) or not isinstance(k, Integral) or not 1 <= k <= self.coarse_k:
            raise ValueError(f"CANC requires an integer k in [1, {self.coarse_k}].")
        self.k = k
        self.bank = {"q_i": {}, "q_t": {}}

    def add_bank(self, frame):
        # 仅在初始化时构建归一化 CLIP 向量索引，不读取邻居的 ViLT token。
        if not frame.item_id.is_unique or self.bank["q_i"].keys() & set(frame.item_id):
            raise ValueError("CANC requires unique memory bank IDs.")
        for key, index in self.bank.items():
            vectors = np.asarray(frame[key].tolist(), dtype=np.float32).reshape(len(frame), -1)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms == 0).any():
                raise ValueError(f"Invalid CANC bank vectors: {key}")
            vectors /= norms
            index.update(zip(frame.item_id, vectors))

    def select(self, query_id, query, ids, labels, target):
        if len(ids) != len(labels):
            raise ValueError(f"Unaligned CANC candidates and labels for {query_id}")
        # 同模态粗排已在检索表中完成。先排除自身，再截取前 19 个候选。
        candidates = [(item, label) for item, label in zip(ids, labels) if item != query_id][:self.coarse_k]
        if len(candidates) < self.k:
            raise ValueError(f"CANC needs {self.k} non-self candidates for {query_id}, got {len(candidates)}")

        q = np.asarray(query, dtype=np.float32).reshape(-1)
        # 与候选库按相同的特征轴求范数，避免近似同分时单条与批量计算的排序差异。
        norm = np.linalg.norm(q, axis=-1)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError(f"Invalid CANC query vector for {query_id}")
        # 缺失行只使用可见模态作为查询；候选使用配对的另一模态。
        index = self.bank[target]
        try:
            keys = np.stack([index[item] for item, _ in candidates])
        except KeyError as exc:
            raise ValueError(f"CANC candidate {exc} for {query_id} is missing from the bank") from exc
        scores = np.einsum("kd,d->k", keys, q / norm)
        # 粗排名次即候选下标。将跨模态排序转回每个候选的名次，再等权相加。
        intra_rank = np.arange(len(candidates))
        cross_rank = np.empty_like(intra_rank)
        cross_rank[np.argsort(-scores, kind="stable")] = intra_rank
        # 两次排序同分均优先原粗排靠前者，选出后直接保留融合顺序。
        order = np.argsort(intra_rank + cross_rank, kind="stable")[:self.k]
        return [candidates[j][0] for j in order], [candidates[j][1] for j in order]
