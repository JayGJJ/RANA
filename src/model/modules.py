import torch.nn as nn
import torch
import torch.nn.functional as F

def token_mean(x, mask=None):
    if mask is None:
        return x.mean(-2)
    m = mask.to(x.dtype).unsqueeze(-1)
    return (x * m).sum(-2) / m.sum(-2).clamp_min(1)


def effective_k(weights):
    # 对每个样本的归一化邻居权重单独计算；仅供日志使用。
    return weights.detach().float().square().sum(dim=-1).reciprocal().clamp(1, weights.size(-1))


class MACRouter(nn.Module):
    def __init__(self, hs=768, **kwargs) -> None:
        super().__init__()
        self.linear_rem = nn.Linear(hs, hs)
        self.linear_ret = nn.Linear(hs, hs)

    def forward(self, rem_fea, ret_fea, **kwargs):
        # 线性投影与 token 均值可交换；保留 K 维以及专家所需的完整序列。
        avg_rem_fea = self.linear_rem(rem_fea.mean(dim=1))
        avg_ret_fea = self.linear_ret(ret_fea.mean(dim=2))
        routing_score = torch.matmul(avg_rem_fea.unsqueeze(1), avg_ret_fea.transpose(2,1))
        return routing_score.squeeze(1).softmax(dim=1)


class CMoEGenerator(nn.Module):
    def __init__(self, k, hs=768, **kwargs):
        super().__init__()
        self.router = MACRouter(hs=hs)
        self.num_expert = k
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hs, hs),
                nn.ReLU(),
                nn.Linear(hs, hs)
            ) for _ in range(self.num_expert)
        ])

    def forward(self, rem_fea, ret_fea, return_effective_k=False, return_weights=False, **kwargs):
        routing_score = self.router(rem_fea, ret_fea)
        expert_outs = []
        for k in range(self.num_expert):
            expert_outs.append(self.experts[k](ret_fea[:, k]))  # [B, S, hs]
        expert_outs = torch.stack(expert_outs, dim=1)  # [B, K, S, hs]
        gen_fea = torch.einsum('bksd,bk->bsd', expert_outs, routing_score)
        if return_weights:
            # 返回本次重建实际使用的路由权重，避免为提示分支重新计算。
            return gen_fea, routing_score
        if return_effective_k:
            return gen_fea, effective_k(routing_score)
        return gen_fea

class _CrossModalAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.linear_out = nn.Linear(dim, dim)

    def _attend(self, query, neighbors, key_mask=None):
        b, k, _, _ = neighbors.shape
        q = self.q_proj(query).unsqueeze(1).expand(b, k, -1, -1)
        keys = self.k_proj(neighbors)
        vals = self.v_proj(neighbors)
        scores = torch.matmul(q, keys.transpose(-2, -1)) * (self.dim ** -0.5)
        if key_mask is not None:
            # 文本作 K/V 时，屏蔽最后一维；整行无有效 token 时也避免 softmax 产生 NaN。
            scores = scores.masked_fill(~key_mask[:, :, None, :], torch.finfo(scores.dtype).min)
        probs = F.softmax(scores, dim=-1)
        if key_mask is not None:
            # 整个邻居都是 padding 时，softmax 的均匀分布也不能贡献上下文。
            probs = probs.masked_fill(~key_mask[:, :, None, :], 0.)
        return torch.matmul(probs, vals)

    def _aggregate(self, context, key_mask=None):
        out = self.linear_out(context)
        if key_mask is None:
            return out.mean(dim=1)
        valid = key_mask.any(dim=-1)
        return token_mean(out.transpose(1, 2), valid[:, None])


class SAIMPrompter(_CrossModalAttention):
    def __init__(self, prompt_len, dim=768):
        super().__init__(dim)
        self.pooling = nn.AdaptiveAvgPool2d((prompt_len, dim))
        self.prompt_len = prompt_len

    def _pool_valid(self, context, valid):
        # 按每条样本的有效 Query 序号划分自适应池化区间，不按补齐后的固定长度切分。
        rank = valid.long().cumsum(dim=1)[:, None] - 1
        lengths = valid.sum(dim=1, keepdim=True)
        bins = torch.arange(self.prompt_len, device=context.device)
        start = lengths * bins // self.prompt_len
        end = (lengths * (bins + 1) + self.prompt_len - 1) // self.prompt_len
        selected = valid[:, None] & (rank >= start[..., None]) & (rank < end[..., None])
        weights = selected.to(context.dtype) / selected.sum(-1, keepdim=True).clamp_min(1)
        return weights[:, None] @ context

    def forward(self, source, neighbors, query_mask=None, key_mask=None):
        if query_mask is None:
            context = self._attend(source.mean(dim=1), neighbors, key_mask)
            return self._aggregate(self.pooling(context), key_mask)
        # 文本作 Q 时，每个位置只平均该位置有内容的邻居。
        query = token_mean(source.transpose(1, 2), query_mask.transpose(1, 2))
        valid = query_mask.any(dim=1)
        context = self._attend(query, neighbors, key_mask)
        prompts = self._aggregate(self._pool_valid(context, valid), key_mask)
        return prompts.masked_fill(~valid.any(dim=1)[:, None, None], 0.)
