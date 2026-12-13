import math
from dataclasses import dataclass
from numbers import Integral
from typing import Any, Optional, Sequence
# 实现 Adaptive-k 选择逻辑，支持 enabled、min_k、similarity_threshold、relative_threshold，并返回 effective_k

@dataclass(frozen=True)
class RetrievalSelection:
    ids: list
    labels: list
    mask: list
    effective_k: int
    # 与筛选、补齐后的候选严格对齐，供证据权重模块使用。
    scores: Optional[list] = None


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    if isinstance(config, dict):
        return config.get(key, default)
    if hasattr(config, "get"):
        return config.get(key, default)
    return getattr(config, key, default)


def _enabled(config: Any) -> bool:
    return bool(_config_get(config, "enabled", False))


def _validate_adaptive_config(config: Any, max_k: int) -> int:
    # Adaptive-k 配置必须先通过范围和阈值校验，避免选择阶段静默接受非法参数。
    min_k = _config_get(config, "min_k", 1)
    if isinstance(min_k, bool) or not isinstance(min_k, Integral):
        raise ValueError("min_k must be an integer between 1 and max_k.")
    if not 1 <= min_k <= max_k:
        raise ValueError("min_k must be between 1 and max_k.")

    similarity_threshold = _config_get(config, "similarity_threshold", None)
    relative_threshold = _config_get(config, "relative_threshold", None)
    if similarity_threshold is None and relative_threshold is None:
        raise ValueError("Adaptive-k requires at least one similarity threshold.")
    if similarity_threshold is not None and not -1.0 <= float(similarity_threshold) <= 1.0:
        raise ValueError("similarity_threshold must be between -1 and 1.")
    if relative_threshold is not None and not 0.0 < float(relative_threshold) <= 1.0:
        raise ValueError("relative_threshold must be between 0 and 1.")
    return min_k


def _score_cutoff(scores: Sequence[float], config: Any) -> float:
    top_score = float(scores[0])
    cutoffs = []

    similarity_threshold = _config_get(config, "similarity_threshold", None)
    if similarity_threshold is not None:
        cutoffs.append(float(similarity_threshold))

    relative_threshold = _config_get(config, "relative_threshold", None)
    # 负分最高分不参与相对阈值计算，但绝对阈值仍独立生效。
    if relative_threshold is not None and top_score > 0:
        cutoffs.append(top_score * float(relative_threshold))

    if cutoffs:
        return max(cutoffs)
    if relative_threshold is not None:
        # 仅有相对阈值且最高分非正时，交给 min_k 提供唯一保底。
        return float("inf")
    return float("-inf")


def construct_query_adaptive_neighborhood(
    candidate_ids: Sequence[Any],
    candidate_labels: Sequence[Any],
    candidate_scores: Sequence[float] = None,
    max_k: int = 5,
    adaptive_k: Any = None,
) -> RetrievalSelection:
    """QANC: Query-Adaptive Neighborhood Constructor（保留固定 K 对照）。"""
    # 支持扩大候选规模的对照实验，保留明确的最大 K 配置边界。
    if isinstance(max_k, bool) or not isinstance(max_k, Integral) or not 1 <= max_k <= 17:
        raise ValueError("max_k must be an integer between 1 and 17.")

    ids = list(candidate_ids)
    labels = list(candidate_labels)
    # 先校验候选字段对齐，避免截断后掩盖数据契约错误。
    if len(ids) != len(labels):
        raise ValueError("Candidate IDs and labels must have the same length.")

    enabled = _enabled(adaptive_k)
    scores = None
    if candidate_scores is not None:
        scores = [float(score) for score in candidate_scores]
        if len(scores) != len(ids):
            raise ValueError("Candidate IDs, labels, and scores must have the same length.")
        if any(not math.isfinite(score) for score in scores):
            raise ValueError("Similarity scores must be finite.")
    if enabled:
        min_k = _validate_adaptive_config(adaptive_k, max_k)
        if len(ids) < min_k:
            raise ValueError("Adaptive-k requires at least min_k retrieval candidates.")
        if candidate_scores is None:
            raise ValueError("Adaptive-k requires similarity scores.")
        if any(left < right for left, right in zip(scores, scores[1:])):
            raise ValueError("Similarity scores must be sorted in non-increasing order.")
    elif not ids:
        raise ValueError("At least one retrieval candidate is required.")

    ids = ids[:max_k]
    labels = labels[:max_k]
    if enabled:
        scores = scores[:max_k]
        # 根据阈值生成有效邻居数，min_k 在严格阈值下提供保底。
        cutoff = _score_cutoff(scores, adaptive_k)
        selected_count = sum(score >= cutoff for score in scores)
        selected_count = min(max(min_k, selected_count), len(ids), max_k)
    else:
        selected_count = min(len(ids), max_k)

    selected_ids = ids[:selected_count]
    selected_labels = labels[:selected_count]
    selected_scores = None if scores is None else scores[:selected_count]
    mask = [True] * selected_count

    while len(selected_ids) < max_k:
        # 模型和 collator 仍需要固定张量形状；重复最后一个有效样本只做 padding，不增加 effective_k。
        selected_ids.append(selected_ids[-1])
        selected_labels.append(selected_labels[-1])
        if selected_scores is not None:
            selected_scores.append(selected_scores[-1])
        # Adaptive-k 的 padding 不参与上下文；固定 k 则所有位置都有效。
        mask.append(not enabled)

    return RetrievalSelection(
        ids=selected_ids,
        labels=selected_labels,
        mask=mask,
        effective_k=sum(mask),
        scores=selected_scores,
    )


# 历史脚本和测试使用的入口。
resolve_retrieval_candidates = construct_query_adaptive_neighborhood
