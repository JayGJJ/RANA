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


def neighbor_mean(x, mask):
    if mask is None:
        return x.mean(dim=1)
    m = mask.view(*mask.shape, *([1] * (x.ndim - 2)))
    return (x * m).sum(dim=1) / m.sum(dim=1)


class CrossRoleEvidence(nn.Module):
    """判别侧的邻居聚合；重建侧仍由原生 MACRouter 和 CMoE 负责。"""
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

    def neighbor_weights(self, image, text, neighbor_image, neighbor_text, query_state=None, neighbor_mask=None):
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
        if neighbor_mask is not None:
            scores = scores.masked_fill(~neighbor_mask[:, None], -torch.inf)
        return scores.softmax(-1)

    def label_prompt(self, image, text, neighbor_image, neighbor_text, label_values, query_state=None, neighbor_mask=None):
        weights = self.neighbor_weights(image, text, neighbor_image, neighbor_text, query_state, neighbor_mask)
        # V 直接使用邻居类别嵌入；不做投影，也不额外叠加等权标签。
        return weights @ label_values, effective_k(weights.squeeze(1))

class MACRouter(nn.Module):
    def __init__(self, hs=768, **kwargs) -> None:
        super().__init__()
        self.linear_rem = nn.Linear(hs, hs)
        self.linear_ret = nn.Linear(hs, hs)

    def forward(self, rem_fea, ret_fea, neighbor_mask=None, **kwargs):
        # 线性投影与 token 均值可交换；保留 K 维以及专家所需的完整序列。
        avg_rem_fea = self.linear_rem(rem_fea.mean(dim=1))
        avg_ret_fea = self.linear_ret(ret_fea.mean(dim=2))
        routing_score = torch.matmul(avg_rem_fea.unsqueeze(1), avg_ret_fea.transpose(2,1))
        logits = routing_score.squeeze(1)
        if neighbor_mask is not None:
            logits = logits.masked_fill(~neighbor_mask, -torch.inf)
        return logits.softmax(dim=1)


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

    def forward(self, rem_fea, ret_fea, return_effective_k=False, neighbor_mask=None, **kwargs):
        routing_score = self.router(rem_fea, ret_fea, neighbor_mask=neighbor_mask)
        expert_outs = []
        for k in range(self.num_expert):
            expert_outs.append(self.experts[k](ret_fea[:, k]))  # [B, S, hs]
        expert_outs = torch.stack(expert_outs, dim=1)  # [B, K, S, hs]
        gen_fea = torch.einsum('bksd,bk->bsd', expert_outs, routing_score)
        if return_effective_k:
            return gen_fea, effective_k(routing_score)
        return gen_fea

class SAIMPrompter(nn.Module):
    def __init__(self, prompt_len,dim=768):
        super(SAIMPrompter, self).__init__()
        self.dim = dim
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.linear_out = nn.Linear(dim, dim)
        self.pooling = nn.AdaptiveAvgPool2d((prompt_len, dim))

    def forward(self, V, r_t, query_mask=None, kv_mask=None):
        prompt = self.attention(neighbor_mean(V, query_mask), r_t, kv_mask)
        return prompt

    def attention(self, query, key_value, kv_mask=None):
        b, k, s, _ = key_value.shape

        q = self.q_proj(query).unsqueeze(1).expand(b, k, -1, -1)  
        k = self.k_proj(key_value)  
        v = self.v_proj(key_value) 

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.dim ** 0.5)  
        attn_probs = F.softmax(attn_scores, dim=-1)

        output = torch.matmul(attn_probs, v)  
        output = self.pooling(output)
        output = self.linear_out(output)
        output = neighbor_mean(output, kv_mask)
        return output
    
