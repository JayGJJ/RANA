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

    def forward(self, rem_fea, ret_fea, return_effective_k=False, neighbor_mask=None,
                return_weights=False, **kwargs):
        routing_score = self.router(rem_fea, ret_fea, neighbor_mask=neighbor_mask)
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


class RoleDifferentialSAIMPrompter(nn.Module):
    """RDCP：跨模态邻居对齐 + 邻居标签条件化 + 双角色差异聚合 + 双流洁净观测角色引导读出。"""
    def __init__(self, dim=768, hidden=128, dropout=0.5, label_film=True,
                 state_film=True, diff_contrast=True, sem_mix=0.5,
                 token_readout="clean_dual_mean", prompt_len=2):
        super().__init__()
        if token_readout not in ("none", "clean_dual_mean"):
            raise ValueError("token_readout must be 'none' or 'clean_dual_mean'.")
        self.dim = dim
        self.sem_mix = float(sem_mix)
        self.token_readout = token_readout
        self.prompt_len = int(prompt_len)

        # 与 SAIM 同构的跨模态 token 级对齐主干（保持全局学习率，不引入目标样本记忆捷径）
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.linear_out = nn.Linear(dim, dim)
        self.pooling = nn.AdaptiveAvgPool2d((2, dim))

        # 零初始化轻量化角色适配器（通过 rdcp_adapter_only 分组施加低学习率与强权重衰减）
        self.label_film = None
        if label_film:
            self.label_film = nn.Sequential(
                nn.Linear(dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 2 * dim),
            )
            nn.init.zeros_(self.label_film[-1].weight)
            nn.init.zeros_(self.label_film[-1].bias)

        self.diff_contrast = bool(diff_contrast)
        self.role_refine = None
        if diff_contrast:
            self.role_refine = nn.Sequential(
                nn.LayerNorm(2 * dim),
                nn.Linear(2 * dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            )
            nn.init.zeros_(self.role_refine[-1].weight)
            nn.init.zeros_(self.role_refine[-1].bias)

        self.state_film = nn.Parameter(torch.zeros(3, 2 * dim)) if state_film else None

        # 双流洁净观测角色引导读出：绕过面向 ITM 的 ViLT pooler，由角色提示聚合未受重建污染的 12 层上下文 token
        self.role_token_scale = None
        self.modal_state_logits = None
        if self.token_readout == "clean_dual_mean":
            self.role_token_scale = nn.Parameter(torch.zeros(2))
            self.modal_state_logits = nn.Parameter(torch.zeros(3, 2))

    @staticmethod
    def _role_token_pool(tokens, role_q, scale, mask=None):
        sim = (F.normalize(role_q, dim=-1).unsqueeze(1) * F.normalize(tokens, dim=-1)).sum(dim=-1)
        logits = scale * sim
        if mask is not None:
            valid = mask.bool()
            has_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
            logits = logits.masked_fill(~safe_valid, -1e4)
        w = F.softmax(logits, dim=-1).to(tokens.dtype)
        return torch.bmm(w.unsqueeze(1), tokens).squeeze(1)

    def pool_modal_tokens(self, text_out, image_out, prompt_out, text_mask=None, image_mask=None, query_state=None):
        if self.token_readout == "none":
            return None
        t_q = prompt_out[:, :self.prompt_len].mean(dim=1)
        i_q = prompt_out[:, self.prompt_len:].mean(dim=1)
        h_t = self._role_token_pool(text_out, t_q, self.role_token_scale[0], text_mask)
        h_i = self._role_token_pool(image_out, i_q, self.role_token_scale[1], image_mask)
        if query_state is None:
            w = F.softmax(self.modal_state_logits.mean(dim=0, keepdim=True), dim=-1).expand(h_t.size(0), -1).to(h_t.dtype)
        else:
            w = F.softmax(self.modal_state_logits[query_state], dim=-1).to(h_t.dtype)
        return w[:, 0:1] * h_t + w[:, 1:2] * h_i

    def _per_neighbor_ctx(self, V, r_t, query_mask=None):
        query = neighbor_mean(V, query_mask)
        b, k, _, _ = r_t.shape
        q = self.q_proj(query).unsqueeze(1).expand(b, k, -1, -1)
        keys = self.k_proj(r_t)
        vals = self.v_proj(r_t)
        scores = torch.matmul(q, keys.transpose(-2, -1)) * (self.dim ** -0.5)
        probs = F.softmax(scores, dim=-1)
        out = torch.matmul(probs, vals)      # [B, K, S_q, D]
        out = self.pooling(out)              # [B, K, 2, D]
        return self.linear_out(out)          # [B, K, 2, D]

    def _aggregate(self, ctx, sem_w, cls_w, kv_mask=None, label_emb=None, query_state=None):
        if self.label_film is not None and label_emb is not None:
            gamma, beta = self.label_film(label_emb.detach()).chunk(2, dim=-1)
            ctx = ctx * (1 + gamma.unsqueeze(2)) + beta.unsqueeze(2)
        if kv_mask is None:
            k = ctx.size(1)
            unif = sem_w.new_full((ctx.size(0), k), 1.0 / k)
        else:
            valid = kv_mask.to(sem_w.dtype)
            unif = valid / valid.sum(1, keepdim=True).clamp_min(1)
        w0 = self.sem_mix * sem_w.detach() + (1.0 - self.sem_mix) * unif
        w1 = cls_w.detach()
        slot0 = torch.einsum("bk,bkd->bd", w0, ctx[:, :, 0])
        slot1 = torch.einsum("bk,bkd->bd", w1, ctx[:, :, 1])
        roles = torch.stack((slot0, slot1), dim=1)  # [B, 2, D]
        if self.role_refine is not None:
            diff = roles - roles.flip(1)
            roles = roles + self.role_refine(torch.cat((roles, diff), dim=-1))
        if self.state_film is not None:
            if query_state is None:
                raise ValueError("RDCP state_film requires query_state.")
            g, b_ = self.state_film[query_state].chunk(2, dim=-1)
            roles = roles * (1 + g.unsqueeze(1)) + b_.unsqueeze(1)
        return roles

    def forward(self, r_i_list, r_t_list, semantic_weights, cls_weights,
                image_mask=None, text_mask=None, label_i=None, label_t=None, query_state=None):
        ctx_i = self._per_neighbor_ctx(r_t_list, r_i_list, text_mask)
        ctx_t = self._per_neighbor_ctx(r_i_list, r_t_list, image_mask)
        i_prompt = self._aggregate(ctx_i, semantic_weights[:, 0], cls_weights[:, 0],
                                   image_mask, label_i, query_state)
        t_prompt = self._aggregate(ctx_t, semantic_weights[:, 1], cls_weights[:, 1],
                                   text_mask, label_t, query_state)
        return i_prompt, t_prompt
