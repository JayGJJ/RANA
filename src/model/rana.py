"""RANA: Role-Aware Neighbor Aggregation."""

import torch
from torch import nn
import torch.nn.functional as F
from .modules import CompletionGenerator, SAIMPrompter, effective_k, token_mean
from .rccp import RCCP
from .rdnw import RDNW
from .vilt import ViltModel


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)

    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()


class RANA(torch.nn.Module):
    def __init__(self,
                 vilt: ViltModel,
                 dataset_name: str,
                 max_text_len: int,
                 max_image_len: int,
                 missing_type: str,
                 device: str,
                 prompt_pos: int,
                 prompt_len: int,
                 dropout_rate: float,
                 k: int,
                 hs=768,
                 recon=True,
                 **kargs):
        super().__init__()
        self.use_rdnw = kargs.get("rdnw", False)
        self.prompter_mode = kargs.get("prompter_mode", "saim")
        if self.prompter_mode not in ("saim", "rccp"):
            raise ValueError("prompter_mode must be saim or rccp.")
        if self.prompter_mode == "rccp" and (not self.use_rdnw or prompt_len != 2):
            raise ValueError("prompter_mode=rccp requires rdnw=true and prompt_len=2.")
        temp = kargs.get("rdnw_attn_temp")
        self.attn_temp = None if temp is None else float(temp)
        if self.attn_temp is not None and not (self.attn_temp > 0 and self.use_rdnw):
            raise ValueError("rdnw_attn_temp requires a positive temperature and rdnw=true.")
        self.use_state_film = kargs.get("rdnw_state_film", False)
        if self.use_state_film and not self.use_rdnw:
            raise ValueError("rdnw_state_film requires rdnw=true.")
        self.complete_label_source = kargs.get("complete_label_source", "i2i")
        if self.complete_label_source not in ("i2i", "dual_fusion"):
            raise ValueError("complete_label_source must be i2i or dual_fusion.")
        if self.complete_label_source == "dual_fusion" and not self.use_rdnw:
            raise ValueError("dual_fusion requires rdnw=true.")
        self.device = device
        self.max_text_len = max_text_len
        self.max_image_len = max_image_len
        self.missing_type = missing_type
        self.dataset_name = dataset_name
        self.recon = recon
        self.embedding_layer = vilt.embeddings
        self.encoder_layer = vilt.encoder.layer
        self.layernorm = vilt.layernorm
        self.prompt_len = prompt_len
        self.prompt_pos = prompt_pos
        self.hs = hs
        if dataset_name == "hatememes":
            cls_num = 2
        elif dataset_name == "food101":
            cls_num = 101
        elif dataset_name == "mmimdb":
            cls_num = 23
        self.cls_num = cls_num
        # freeze the pretrained multi-modal transformer
        self.freeze()

        # define training component
        self.pooler = vilt.pooler

        # define the filter for completion of missing information
        if missing_type == "text":
            self.generator = CompletionGenerator(k=k, hs=hs)
        elif missing_type == "image":
            self.generator = CompletionGenerator(k=k, hs=hs)
        elif missing_type == "both":
            self.generator_t = CompletionGenerator(k=k, hs=hs)
            self.generator_i = CompletionGenerator(k=k, hs=hs)

        # 各提示器在相同位置初始化共享的 Q/K/V 和输出投影。
        if self.prompter_mode == "rccp":
            self.prompter = RCCP(
                dim=hs, query_weighting=kargs.get("rccp_query_weighting", "role"))
        else:
            self.prompter = SAIMPrompter(prompt_len=prompt_len, dim=hs)

        self.label_enhanced = nn.Parameter(torch.randn(cls_num, hs))
        self.classifier = nn.Sequential(
                nn.Linear(hs * 2, hs * 2),
                nn.LayerNorm(hs * 2),
                nn.GELU(),
                nn.Linear(hs * 2, hs),
            )
        self.classifier.apply(init_weights)
        self.rdnw = None
        if self.use_rdnw:
            if dataset_name not in ("hatememes", "mmimdb", "food101") or missing_type not in ("text", "image", "both"):
                raise ValueError("Unsupported RDNW dataset or missing type.")
            head_kwargs = dict(dropout=kargs.get("rdnw_dropout", 0.0),
                               state_film=self.use_state_film, attn_temp=self.attn_temp)
            self.rdnw = RDNW(hs, **head_kwargs)

    def _load_from_state_dict(self, state_dict, prefix, *args):
        # 兼容旧检查点前缀（roles -> rdnw；generator*.router/experts -> completion_head/candidate_projectors）。
        renames = (
            ("roles.", "rdnw."),
            ("generator.router.", "generator.completion_head."),
            ("generator_t.router.", "generator_t.completion_head."),
            ("generator_i.router.", "generator_i.completion_head."),
            ("generator.experts.", "generator.candidate_projectors."),
            ("generator_t.experts.", "generator_t.candidate_projectors."),
            ("generator_i.experts.", "generator_i.candidate_projectors."),
        )
        for key in list(state_dict):
            for old_sub, new_sub in renames:
                old_full = prefix + old_sub
                if key.startswith(old_full):
                    new_key = prefix + new_sub + key[len(old_full):]
                    if new_key not in state_dict:
                        state_dict[new_key] = state_dict.pop(key)
                    break
        super()._load_from_state_dict(state_dict, prefix, *args)

    def _neighbor_labels(self, labels):
        if self.dataset_name == "mmimdb":
            # 多标签邻居使用类别嵌入之和，不按正标签数归一化。
            return labels.to(self.label_enhanced.dtype) @ self.label_enhanced
        return self.label_enhanced[labels]

    def _label_weights(self, features, text_missing, image_missing):
        state = None
        if self.use_state_film:
            # 使用已解码的掩码，而非原始 missing_mask，统一单缺失与 both 的编码。
            state = torch.full_like(text_missing, 2, dtype=torch.long)
            state.masked_fill_(text_missing, 0).masked_fill_(image_missing, 1)
        return self.rdnw.neighbor_weights(*features, query_state=state)

    def freeze(self):
        for param in self.embedding_layer.parameters():
            param.requires_grad = False
        for param in self.encoder_layer.parameters():
            param.requires_grad = False
        for param in self.layernorm.parameters():
            param.requires_grad = False

    def forward(self,
                input_ids: torch.Tensor,
                pixel_values: torch.Tensor,
                pixel_mask: torch.Tensor,
                token_type_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                r_t_list: torch.Tensor,
                r_i_list: torch.Tensor,
                r_l_list: torch.Tensor,
                missing_mask: torch.Tensor,
                image_token_type_idx=1, return_missing_prediction=False,
                neighbor_text_mask=None, paired_text_mean=None, t2t_text_mean=None,
                t2t_image_mean=None, t2t_labels=None):
        embedding, attention_mask = self.embedding_layer(input_ids=input_ids,
                                                         attention_mask=attention_mask,
                                                         token_type_ids=token_type_ids,
                                                         inputs_embeds=None,
                                                         image_embeds=None,
                                                         pixel_values=pixel_values,
                                                         pixel_mask=pixel_mask,
                                                         image_token_type_idx=image_token_type_idx)
        # 此时仅有独立模态嵌入。缺失侧替换完成之前禁止送入跨模态编码器。
        text_emb = embedding[:, :self.max_text_len, :]
        image_emb = embedding[:, self.max_text_len:, :]
        if self.use_rdnw and neighbor_text_mask is not None:
            # SAIM 与 RCCP 统一清除邻居文本 padding，避免影响重建路由和提示。
            neighbor_text_mask = neighbor_text_mask.bool()
            r_t_list = r_t_list.masked_fill(~neighbor_text_mask.unsqueeze(-1), 0.)
        recon_loss = 0
        text_missing = (missing_mask == 0) & (self.missing_type in ("text", "both"))
        image_missing = (missing_mask == (1 if self.missing_type == "both" else 0)) & (
            self.missing_type in ("image", "both"))
        if self.missing_type in ("text", "image"):
            source, neighbors = (image_emb, r_t_list) if self.missing_type == "text" else (text_emb, r_i_list)
            padding = self.generator(source, neighbors, return_weights=self.use_rdnw)
            if self.rdnw is not None:
                padding, rec_weights = padding
        if self.missing_type == "text":
            missing_mask_t = missing_mask.view(-1, 1, 1).expand(-1,self.max_text_len, self.hs)

            text_emb = text_emb * missing_mask_t + padding * (1-missing_mask_t)
            if self.recon:
                mask = (1-missing_mask_t)
                recon_loss = F.mse_loss(text_emb, padding, reduction='none')
                recon_loss = recon_loss * mask
                recon_loss = recon_loss.mean()

        elif self.missing_type == "image":
            missing_mask_i = missing_mask.view(-1, 1, 1).expand(-1, self.max_image_len, self.hs)
            image_emb = image_emb * missing_mask_i + padding * (1-missing_mask_i)
            if self.recon:
                # Only compute reconstruction loss for missing positions
                mask = (1-missing_mask_i)
                recon_loss = F.mse_loss(image_emb, padding, reduction='none')
                recon_loss = recon_loss * mask
                recon_loss = recon_loss.mean()

        elif self.missing_type == "both":
            ti = text_missing.nonzero(as_tuple=True)[0]
            ii = image_missing.nonzero(as_tuple=True)[0]
            # 空组仍传零行张量，保留 AdamW 所需的零梯度，而不计算无关样本。
            padding_t = self.generator_t(image_emb.index_select(0, ti), r_t_list.index_select(0, ti),
                                         return_weights=self.use_rdnw)
            padding_i = self.generator_i(text_emb.index_select(0, ii), r_i_list.index_select(0, ii),
                                         return_weights=self.use_rdnw)
            if self.use_rdnw:
                padding_t, weights_t = padding_t
                padding_i, weights_i = padding_i
                # 对齐生成器与判别分支的邻居顺序；完整行不使用重建权重。
                rec_weights = weights_t.new_zeros((text_emb.shape[0], weights_t.size(1)))
                rec_weights.index_copy_(0, ti, weights_t).index_copy_(0, ii, weights_i)
            text_emb = text_emb.index_copy(0, ti, padding_t.to(text_emb.dtype))
            image_emb = image_emb.index_copy(0, ii, padding_i.to(image_emb.dtype))
            if self.recon:
                # 保留旧分支按整批元素数归一化的语义；clean MSE 仍由 trainer 计算。
                recon_loss_t = F.mse_loss(text_emb.index_select(0, ti), padding_t, reduction="sum") / text_emb.numel()
                recon_loss_i = F.mse_loss(image_emb.index_select(0, ii), padding_i, reduction="sum") / image_emb.numel()
                recon_loss = recon_loss_t + recon_loss_i

        if self.prompter_mode == "saim":
            # 仅修正 RDNW 对照的提示掩码，rdnw=false 保留原基线。
            mask = neighbor_text_mask if self.use_rdnw else None
            i_prompt = self.prompter(r_t_list, r_i_list, query_mask=mask)
            t_prompt = self.prompter(r_i_list, r_t_list, key_mask=mask)

        label_cls = self.label_enhanced
        neighbor_label_i = self._neighbor_labels(r_l_list)
        label_emb = neighbor_label_i
        if self.use_rdnw:
            text_mask = attention_mask[:, :self.max_text_len].bool()
            image_mask = attention_mask[:, self.max_text_len:].bool()
            # 恢复侧使用全部生成槽；真实缺失文本的有效长度不能进入预测分支。
            tm = text_mask | text_missing[:, None]
            im = image_mask | image_missing[:, None]
            image_ctx = token_mean(r_i_list)
            text_ctx = token_mean(r_t_list, neighbor_text_mask)
            dual = self.complete_label_source == "dual_fusion"
            idx = (~(text_missing | image_missing)).nonzero(as_tuple=True)[0]
            # 双路完整样本的文本邻居来自 t2t；计算 i2i 权重时换成同 ID 的文本。
            nt = text_ctx
            if paired_text_mean is not None:
                nt = nt.index_copy(0, idx, paired_text_mean)
            elif dual and idx.numel():
                raise ValueError("dual_fusion needs paired i2i text for complete rows.")
            features = (token_mean(image_emb, im), token_mean(text_emb, tm), image_ctx, nt)
            w = self._label_weights(features, text_missing, image_missing)
            label_emb = w @ label_emb
            cls_effective_k = effective_k(w.squeeze(1))
            if dual and idx.numel():
                if any(x is None for x in (t2t_image_mean, t2t_text_mean, t2t_labels)):
                    raise ValueError("dual_fusion needs paired t2t features and labels for complete rows.")
                # 复用同一判别头策略，但各路在自己的 K 个邻居上独立归一化。
                second = (features[0][idx], features[1][idx], t2t_image_mean, t2t_text_mean)
                wt = self._label_weights(second, text_missing[idx], image_missing[idx])
                t2t_emb = self._neighbor_labels(t2t_labels)
                fused = 0.5 * (label_emb[idx] + wt @ t2t_emb)
                label_emb = label_emb.index_copy(0, idx, fused)
                # 统计每路在 K 个候选内的集中程度，不把两路当作一个 2K 邻域。
                complete_k = 0.5 * (cls_effective_k[idx] + effective_k(wt.squeeze(1)))
                cls_effective_k = cls_effective_k.index_copy(0, idx, complete_k)
            if self.prompter_mode == "rccp":
                text_cls = w.squeeze(1)
                text_source = image_ctx
                if dual and idx.numel():
                    # 完整行的文本 K/V 来自 t2t，构造 Q 时使用这批邻居的配对图像。
                    text_cls = text_cls.index_copy(0, idx, wt.squeeze(1))
                    text_source = text_source.index_copy(0, idx, t2t_image_mean)
                # 完整行的补全 Query 等权；缺失行复用本次重建的路由权重。
                semantic = rec_weights.detach().index_fill(0, idx, 1.0 / rec_weights.size(1))
                semantic = semantic[:, None].expand(-1, 2, -1)
                cls = torch.stack((w.squeeze(1), text_cls), dim=1)
                sources = torch.stack((nt, text_source), dim=1)
                i_prompt, t_prompt = self.prompter(
                    r_i_list, r_t_list, sources, semantic, cls)
        else:
            label_emb = label_emb.mean(dim=1)
        label_emb = label_emb.view(-1, 1, self.hs)

        output = torch.cat([text_emb, image_emb], dim=1)
        for i, layer_module in enumerate(self.encoder_layer):
            if i == self.prompt_pos:
                output = torch.cat([label_emb, t_prompt, i_prompt, output], dim=1)
                N = embedding.shape[0]
                attention_mask = torch.cat([torch.ones(N, 1 + self.prompt_len * 2).to(self.device), attention_mask], dim=1)
                layer_outputs = layer_module(output,
                                             attention_mask=attention_mask
                                            )
                output = layer_outputs[0]
            else:
                layer_outputs = layer_module(output,
                                             attention_mask=attention_mask
                                             )
                output = layer_outputs[0]
        output = self.layernorm(output)
        output = self.pooler(output)
        output = torch.cat([output, label_emb.squeeze(1)], dim=1)
        output = self.classifier(output)
        label_cls = label_cls.repeat(N, 1,1)
        label_cls = label_cls.transpose(-1,-2)
        output = output.unsqueeze(1)
        output = torch.matmul(output, label_cls)
        output = output.squeeze(1)
        result = {
            "output":output,
            "recon_loss":recon_loss
            }
        if return_missing_prediction:
            result["missing_prediction"] = {}
            if self.missing_type in ("both", "text"):
                result["missing_prediction"]["text"] = padding_t if self.missing_type == "both" else padding[text_missing]
            if self.missing_type in ("both", "image"):
                result["missing_prediction"]["image"] = padding_i if self.missing_type == "both" else padding[image_missing]
        if self.use_rdnw:
            result["evidence_missing_mask"] = text_missing | image_missing
            result["cls_effective_k"] = cls_effective_k
            if self.complete_label_source == "dual_fusion" and idx.numel():
                mixed = (r_l_list != r_l_list[:, :1]).flatten(1).any(1)
                mixed[idx] |= (t2t_labels != r_l_list[idx, :1]).flatten(1).any(1)
                result["cls_mixed_labels"] = mixed
            result["rec_effective_k"] = effective_k(rec_weights[result["evidence_missing_mask"]])
        return result
