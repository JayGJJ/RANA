import torch
from torch import nn
import torch.nn.functional as F
from .modules import (CMoEGenerator, SAIMPrompter, RoleDifferentialSAIMPrompter,
                      CrossRoleEvidence, effective_k, token_mean, neighbor_mean)
from .vilt import ViltModel


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        module.weight.data.normal_(mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        module.bias.data.zero_()
        module.weight.data.fill_(1.0)

    if isinstance(module, nn.Linear) and module.bias is not None:
        module.bias.data.zero_()


class redeem(torch.nn.Module):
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
        super(redeem, self).__init__()
        self.cross_role = kargs.get("cross_role", False)
        self.prompter_mode = kargs.get("prompter_mode", "saim")
        if self.prompter_mode not in ("saim", "rdcp"):
            raise ValueError("prompter_mode must be saim or rdcp.")
        if self.prompter_mode == "rdcp" and (not self.cross_role or prompt_len != 2):
            raise ValueError("prompter_mode=rdcp requires cross_role=true and prompt_len=2.")
        self.rdcp_state_film = bool(kargs.get("rdcp_state_film", True))
        temp = kargs.get("cross_role_attn_temp")
        self.attn_temp = None if temp is None else float(temp)
        if self.attn_temp is not None and not (self.attn_temp > 0 and self.cross_role):
            raise ValueError("cross_role_attn_temp requires a positive temperature and cross_role=true.")
        self.use_state_film = kargs.get("cross_role_state_film", False)
        if self.use_state_film and not self.cross_role:
            raise ValueError("cross_role_state_film requires cross_role=true.")
        self.complete_label_source = kargs.get("complete_label_source", "i2i")
        if self.complete_label_source not in ("i2i", "dual_fusion"):
            raise ValueError("complete_label_source must be i2i or dual_fusion.")
        if self.complete_label_source == "dual_fusion" and not self.cross_role:
            raise ValueError("dual_fusion requires cross_role=true.")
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
            self.generator = CMoEGenerator(k=k, hs=hs)
        elif missing_type == "image":
            self.generator = CMoEGenerator(k=k, hs=hs)
        elif missing_type == "both":
            self.generator_t = CMoEGenerator(k=k, hs=hs)
            self.generator_i = CMoEGenerator(k=k, hs=hs)

        self.prompter = SAIMPrompter(prompt_len=prompt_len, dim=hs) if self.prompter_mode == "saim" else None

        self.label_enhanced = nn.Parameter(torch.randn(cls_num, hs))
        self.classifier = nn.Sequential(
                nn.Linear(hs * 2, hs * 2),
                nn.LayerNorm(hs * 2),
                nn.GELU(),
                nn.Linear(hs * 2, hs),
            )
        self.classifier.apply(init_weights)
        self.roles = None
        if self.cross_role:
            if dataset_name not in ("hatememes", "mmimdb", "food101") or missing_type not in ("text", "image", "both"):
                raise ValueError("Unsupported cross-role dataset or missing type.")
            head_kwargs = dict(dropout=kargs.get("cross_role_dropout", 0.0),
                               state_film=self.use_state_film, attn_temp=self.attn_temp)
            self.roles = CrossRoleEvidence(hs, **head_kwargs)
        # 在原有模块之后初始化，保持 SAIM 对照模式的参数顺序和初始化完全不变。
        if self.prompter_mode == "rdcp":
            self.rdcp = RoleDifferentialSAIMPrompter(
                dim=hs,
                hidden=128 if kargs.get("rdcp_hidden") is None else int(kargs.get("rdcp_hidden")),
                dropout=kargs.get("rdcp_dropout", 0.5),
                label_film=bool(kargs.get("rdcp_label_film", True)),
                state_film=self.rdcp_state_film,
                diff_contrast=bool(kargs.get("rdcp_diff_contrast", True)),
                sem_mix=float(kargs.get("rdcp_sem_mix", 0.5)),
                token_readout=str(kargs.get("rdcp_token_readout", "clean_dual_mean")),
                prompt_len=prompt_len,
            )
            if self.rdcp.token_readout == "clean_dual_mean":
                for p in self.pooler.parameters():
                    p.requires_grad = False
        else:
            self.rdcp = None

    def _saim_prompts(self, images, texts, image_mask, text_mask):
        return (self.prompter(texts, images, text_mask, image_mask),
                self.prompter(images, texts, image_mask, text_mask))

    @staticmethod
    def _semantic_weights(rec_weights, complete_idx, neighbor_mask):
        # 完整行仅在提示分支使用等权语义上下文，不改变生成器或重建有效 K。
        if not complete_idx.numel():
            return rec_weights
        if neighbor_mask is None:
            k = rec_weights.size(1)
            uniform = rec_weights.new_full((complete_idx.numel(), k), 1. / k)
        else:
            valid = neighbor_mask[complete_idx].to(rec_weights.dtype)
            uniform = valid / valid.sum(1, keepdim=True).clamp_min(1)
        return rec_weights.index_copy(0, complete_idx, uniform)

    def _neighbor_labels(self, labels):
        if self.dataset_name == "mmimdb":
            # 多标签邻居使用类别嵌入之和，不按正标签数归一化。
            return labels.to(self.label_enhanced.dtype) @ self.label_enhanced
        return self.label_enhanced[labels]

    def _label_weights(self, features, text_missing, image_missing, neighbor_mask=None):
        state = None
        if self.use_state_film:
            # 使用已解码的掩码，而非原始 missing_mask，统一单缺失与 both 的编码。
            state = torch.full_like(text_missing, 2, dtype=torch.long)
            state.masked_fill_(text_missing, 0).masked_fill_(image_missing, 1)
        return self.roles.neighbor_weights(*features, query_state=state, neighbor_mask=neighbor_mask)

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
                t2t_image_mean=None, t2t_labels=None, image_neighbor_mask=None, text_neighbor_mask=None):
        embedding, attention_mask = self.embedding_layer(input_ids=input_ids,
                                                         attention_mask=attention_mask,
                                                         token_type_ids=token_type_ids,
                                                         inputs_embeds=None,
                                                         image_embeds=None,
                                                         pixel_values=pixel_values,
                                                         pixel_mask=pixel_mask,
                                                         image_token_type_idx=image_token_type_idx)
        clean_text_out, clean_image_out = None, None
        clean_text_mask = attention_mask[:, :self.max_text_len].bool()
        clean_image_mask = attention_mask[:, self.max_text_len:].bool()
        if self.rdcp is not None and self.rdcp.token_readout == "clean_dual_mean":
            with torch.no_grad():
                clean_out = embedding
                for layer_module in self.encoder_layer:
                    clean_out = layer_module(clean_out, attention_mask=attention_mask)[0]
                clean_out = self.layernorm(clean_out)
                clean_text_out = clean_out[:, :self.max_text_len]
                clean_image_out = clean_out[:, self.max_text_len:]
        text_emb = embedding[:, :self.max_text_len, :]
        image_emb = embedding[:, self.max_text_len:, :]
        recon_loss = 0
        text_missing = (missing_mask == 0) & (self.missing_type in ("text", "both"))
        image_missing = (missing_mask == (1 if self.missing_type == "both" else 0)) & (
            self.missing_type in ("image", "both"))
        if self.missing_type in ("text", "image"):
            source, neighbors = (image_emb, r_t_list) if self.missing_type == "text" else (text_emb, r_i_list)
            mask = text_neighbor_mask if self.missing_type == "text" else image_neighbor_mask
            padding = self.generator(source, neighbors, return_weights=self.cross_role, neighbor_mask=mask)
            if self.roles is not None:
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
                                         return_weights=self.cross_role,
                                         neighbor_mask=None if text_neighbor_mask is None else text_neighbor_mask[ti])
            padding_i = self.generator_i(text_emb.index_select(0, ii), r_i_list.index_select(0, ii),
                                         return_weights=self.cross_role,
                                         neighbor_mask=None if image_neighbor_mask is None else image_neighbor_mask[ii])
            if self.cross_role:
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

        if self.prompter is not None:
            i_prompt, t_prompt = self._saim_prompts(r_i_list, r_t_list, image_neighbor_mask, text_neighbor_mask)

        label_cls = self.label_enhanced
        neighbor_label_i = self._neighbor_labels(r_l_list)
        label_emb = neighbor_label_i
        if self.cross_role:
            text_mask = attention_mask[:, :self.max_text_len].bool()
            image_mask = attention_mask[:, self.max_text_len:].bool()
            # 恢复侧使用全部生成槽；真实缺失文本的有效长度不能进入预测分支。
            tm = text_mask | text_missing[:, None]
            im = image_mask | image_missing[:, None]
            nt = token_mean(r_t_list, neighbor_text_mask)
            need_t2t = self.complete_label_source == "dual_fusion" or self.rdcp is not None
            if paired_text_mean is not None or need_t2t:
                idx = (~(text_missing | image_missing)).nonzero(as_tuple=True)[0]
            if paired_text_mean is not None:
                nt = nt.index_copy(0, idx, paired_text_mean)
            features = (token_mean(image_emb, im), token_mean(text_emb, tm), token_mean(r_i_list), nt)
            w = self._label_weights(features, text_missing, image_missing, image_neighbor_mask)
            label_emb = w @ label_emb
            cls_effective_k = effective_k(w.squeeze(1))
            if need_t2t and idx.numel():
                if any(x is None for x in (paired_text_mean, t2t_image_mean, t2t_text_mean)):
                    raise ValueError("RDCP and dual_fusion need paired i2i and t2t features for complete rows.")
                # 复用同一判别头策略，但各路在自己的 K 个邻居上独立归一化。
                second = (features[0][idx], features[1][idx], t2t_image_mean, t2t_text_mean)
                wt = self._label_weights(second, text_missing[idx], image_missing[idx],
                                         None if text_neighbor_mask is None else text_neighbor_mask[idx])
            if self.complete_label_source == "dual_fusion" and idx.numel():
                if t2t_labels is None:
                    raise ValueError("dual_fusion needs t2t labels for complete rows.")
                fused = 0.5 * (label_emb[idx] + wt @ self._neighbor_labels(t2t_labels))
                label_emb = label_emb.index_copy(0, idx, fused)
                # 统计每路在 K 个候选内的集中程度，不把两路当作一个 2K 邻域。
                complete_k = 0.5 * (cls_effective_k[idx] + effective_k(wt.squeeze(1)))
                cls_effective_k = cls_effective_k.index_copy(0, idx, complete_k)
            if self.rdcp is not None:
                text_cls = w.squeeze(1)
                if idx.numel():
                    text_cls = text_cls.index_copy(0, idx, wt.squeeze(1))
                semantic = torch.stack((self._semantic_weights(rec_weights, idx, image_neighbor_mask),
                                        self._semantic_weights(rec_weights, idx, text_neighbor_mask)), dim=1)
                cls = torch.stack((w.squeeze(1), text_cls), dim=1)
                rdcp_state = torch.full_like(text_missing, 2, dtype=torch.long)
                rdcp_state.masked_fill_(text_missing, 0).masked_fill_(image_missing, 1)
                neighbor_label_t = neighbor_label_i
                if idx.numel():
                    if t2t_labels is not None:
                        neighbor_label_t = neighbor_label_t.index_copy(0, idx, self._neighbor_labels(t2t_labels))
                    else:
                        neighbor_label_t = neighbor_label_t.clone()
                        neighbor_label_t[idx] = 0
                i_prompt, t_prompt = self.rdcp(
                    r_i_list, r_t_list, semantic, cls,
                    image_mask=image_neighbor_mask, text_mask=text_neighbor_mask,
                    label_i=neighbor_label_i, label_t=neighbor_label_t, query_state=rdcp_state,
                )
        else:
            label_emb = neighbor_mean(label_emb, image_neighbor_mask)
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
        p_end = 1 + self.prompt_len * 2
        if self.rdcp is not None and self.rdcp.token_readout == "clean_dual_mean":
            output = self.rdcp.pool_modal_tokens(
                clean_text_out, clean_image_out, output[:, 1:p_end],
                text_mask=clean_text_mask, image_mask=clean_image_mask, query_state=rdcp_state,
            )
        else:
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
        if self.cross_role or image_neighbor_mask is not None:
            result["evidence_missing_mask"] = text_missing | image_missing
        if self.cross_role:
            result["cls_effective_k"] = cls_effective_k
            dual = self.complete_label_source == "dual_fusion" and idx.numel()
            if dual or image_neighbor_mask is not None:
                def differs(labels, ref, mask):
                    different = (labels != ref).reshape(*labels.shape[:2], -1).any(-1)
                    return (different if mask is None else different & mask).any(1)
                mixed = differs(r_l_list, r_l_list[:, :1], image_neighbor_mask)
                if dual:
                    mixed[idx] |= differs(t2t_labels, r_l_list[idx, :1],
                                          None if text_neighbor_mask is None else text_neighbor_mask[idx])
                result["cls_mixed_labels"] = mixed
            result["rec_effective_k"] = effective_k(rec_weights[result["evidence_missing_mask"]])
        return result
