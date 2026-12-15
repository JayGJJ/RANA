"""从 REDEEM 根目录运行：PYTHONPATH=src python src/scripts/smoke_hatememes_both.py"""
import argparse
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
import torch

from canc import CANC
from model.redeem import redeem
from model.vilt import ViltConfig, ViltModel
from utils.core_tools import Collator, compute_loss, get_dataset, get_optim, load_model
from utils.trainer import NeighborStats, clean_reconstruction_loss


def check(mode, roles, device, collator):
    config = dict(dataset_name="hatememes", model_name="redeem", missing_type=mode,
                  missing_rate=0.7, k=2, max_text_len=128, max_image_len=145,
                  prompt_pos=0, prompt_len=2, dropout_rate=0.2,
                  cross_role=roles, cross_role_dropout=0.2, device=device)
    model = load_model(**config).to(device)
    masks = (2, 1, 0, 0) if mode == "both" else (1, 0)
    for split in ("train", "valid", "test") if mode == "both" else ("train",):
        train = split == "train"
        ds = get_dataset(split=split, clean_reconstruction=True, **config)
        model.train(train)
        mask_array = np.asarray(ds.missing_mask_list)
        indices = [np.flatnonzero(mask_array == m)[masks[:i].count(m)] for i, m in enumerate(masks)]
        rows = [ds[i] for i in indices]
        for i, row, mask in zip(indices, rows, masks):
            modality = ("text", "image", None)[mask] if mode == "both" else (mode if mask == 0 else None)
            if train and modality:
                expected = np.load(f"dataset/memory_bank/hatememes/{modality}/{ds.id_list[i]}.npy")
                np.testing.assert_array_equal(row["clean_target"], expected)
            if roles:
                ids = (ds.t2t_list if modality == "image" else ds.i2i_list)[i][:ds.k]
                assert row["neighbor_texts"] == [ds.bank_text[item] for item in ids]
                assert ("paired_text" in row) == (modality is None)
            if not train:
                assert "clean_target" not in row and "clean_text" not in row
        batches = [rows]
        if train and mode == "both":
            batches.extend([[row] for row in rows[:3]])  # 全完整、全缺图、全缺文本
        for group in batches:
            batch = {k: v.to(device) for k, v in collator(group).items()}
            labels = batch.pop("label")
            targets = {m: batch.pop(f"clean_{m}_target", None) for m in ("text", "image")}
            mask = batch.pop("target_mask", None)
            with torch.set_grad_enabled(train):
                out = model(**batch, return_missing_prediction=train)
                assert out["output"].shape == (len(group), 2) and out["output"].isfinite().all()
                if roles:
                    stats = NeighborStats()
                    stats.update(out, batch)
                    n = sum(row["missing_mask"] != (2 if mode == "both" else 1) for row in group)
                    assert stats.totals[-1].item() == n
                if not train:
                    assert "missing_prediction" not in out and all(t is None for t in targets.values())
                    continue
                predictions = out.pop("missing_prediction")
                mse = clean_reconstruction_loss(predictions, targets, mask)
                # 独立计算分组参考值，覆盖文本 padding、两组不等大和空组。
                total, count = 0., 0
                for m, pred in predictions.items():
                    n = len(pred)
                    if n:
                        diff = pred.detach() - targets[m]
                        total += n * (diff[mask] if m == "text" else diff).square().mean().item()
                        count += n
                assert np.isclose(mse.item(), total / max(count, 1))
                if count:
                    assert mse.item() > 0
                out["recon_loss"] = mse
                model.zero_grad(set_to_none=True)
                compute_loss(labels, "hatememes", **out).backward()
                if mode == "both":
                    for m, gen in (("text", model.generator_t), ("image", model.generator_i)):
                        if len(predictions[m]):
                            grad = next(gen.experts.parameters()).grad
                            assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
        print(f"PASS {mode=} {roles=} {split=}", flush=True)


def check_attention_mask():
    cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                     num_hidden_layers=1, vocab_size=32, image_size=16, patch_size=8,
                     position_embedding_type="none")
    vilt = ViltModel(cfg).eval()
    attention = vilt.encoder.layer[0].attention.attention
    x = torch.randn(2, 4, 16, requires_grad=True)
    mask = torch.tensor([[1, 1, 0, 0], [1, 0, 1, 1]])
    output, probs = attention(x, mask, output_attentions=True)
    # 旧版沿 Query 维广播，对同一行所有 Key 加相同偏置，softmax 结果不变。
    ref, expected = attention(x, output_attentions=True)
    torch.testing.assert_close(probs, expected)
    torch.testing.assert_close(output, ref)
    print("PASS ViLT: original 2D query-bias mask")


def check_canc():
    # 第 20 个候选即使跨模态最高也不能入选；同分保留粗排相对顺序。
    ids = list(range(21))
    labels = [[i, -i] for i in ids]
    vectors = [[-1., 0.]] * len(ids)
    vectors[0] = vectors[20] = [1., 0.]
    vectors[1], vectors[2], vectors[3] = [0., 1.], [10., 10.], [1., 1.]
    vectors[4], vectors[19] = [2., 1.], [3., 1.]
    frame = pd.DataFrame(dict(item_id=ids, q_t=vectors, q_i=vectors[::-1]))
    selector = CANC(3)
    selector.add_bank(frame)
    # q_t 跨模态前五为 [19, 4, 2, 3, 1]，候选 1~4 的名次和为 [6, 5, 7, 6]。
    for key, expected in (("q_t", [2, 1, 4]), ("q_i", [1, 2, 3])):
        selected, values = selector.select(0, [1., 0.], ids, labels, key)
        assert selected == expected and values == [labels[i] for i in expected]
    full = CANC(19)
    full.add_bank(frame)
    assert set(full.select(0, [1., 0.], ids, labels, "q_t")[0]) == set(range(1, 20))
    for k in (0, 20, 2.5):
        with np.testing.assert_raises(ValueError):
            CANC(k)
    with np.testing.assert_raises(ValueError):
        selector.select(0, [1., 0.], ids[:3], labels[:3], "q_t")
    print("PASS CANC: self exclusion, Top-19, equal rank sum, stable ties and paired labels")


def check_rdcp(build, args, extras):
    for invalid in (
        dict(prompter_mode="other"),
        dict(prompter_mode="rdcp", cross_role=False),
        dict(prompter_mode="rdcp", prompt_len=1),
        dict(prompter_mode="rdcp", rdcp_token_readout="invalid"),
    ):
        try:
            build(**invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid RDCP configuration accepted: {invalid}")

    opts = dict(complete_label_source="dual_fusion", cross_role_state_film=True, cross_role_attn_temp=1.)
    saim = build(**opts).eval()
    case = build(**opts, prompter_mode="rdcp", rdcp_hidden=8, rdcp_dropout=0.0,
                 rdcp_label_film=True, rdcp_state_film=True, rdcp_diff_contrast=True,
                 rdcp_sem_mix=0.5, rdcp_token_readout="clean_dual_mean").eval()
    head = case.rdcp
    assert saim.rdcp is None and case.prompter is None
    assert all(not p.requires_grad for p in case.pooler.parameters())
    # 比较两种提示器时，显式对齐非提示器参数。
    diff = case.load_state_dict(saim.state_dict(), strict=False)
    assert all(k.startswith("rdcp.") for k in diff.missing_keys)
    assert all(k.startswith("prompter.") for k in diff.unexpected_keys)

    # 独立校验权重梯度隔离与双流洁净读出零初始化行为。
    images = torch.randn(2, 3, 5, 16, requires_grad=True)
    texts = torch.randn(2, 3, 4, 16, requires_grad=True)
    rec = torch.tensor([[.8, .2, 0.], [.2, .3, .5]], requires_grad=True)
    cls = torch.tensor([[.1, .9, 0.], [.7, .2, .1]], requires_grad=True)
    lab_i = torch.randn(2, 3, 16, requires_grad=True)
    lab_t = torch.randn(2, 3, 16, requires_grad=True)
    q_state = torch.tensor([0, 2], dtype=torch.long)
    prompts = head(images, texts, rec[:, None].expand(-1, 2, -1), cls[:, None].expand(-1, 2, -1),
                   label_i=lab_i, label_t=lab_t, query_state=q_state)
    # 零初始化 token_readout 应精确退化为 0.5*(masked_mean(text) + masked_mean(image))
    t_out = torch.randn(2, 4, 16)
    i_out = torch.randn(2, 5, 16)
    t_m = torch.tensor([[True, True, False, False], [True, True, True, False]])
    i_m = torch.ones(2, 5, dtype=torch.bool)
    p_out = torch.cat((prompts[1], prompts[0]), dim=1)
    pooled = head.pool_modal_tokens(t_out, i_out, p_out, text_mask=t_m, image_mask=i_m, query_state=q_state)
    t_ref = (t_out * t_m.unsqueeze(-1)).sum(1) / t_m.sum(1, keepdim=True)
    i_ref = i_out.mean(1)
    torch.testing.assert_close(pooled, 0.5 * (t_ref + i_ref), atol=1e-6, rtol=1e-6)
    (sum(p.square().mean() for p in prompts) + pooled.square().mean()).backward()
    assert rec.grad is None and cls.grad is None and lab_i.grad is None and lab_t.grad is None
    assert images.grad.isfinite().all() and texts.grad.isfinite().all()

    # 真实混合 batch：验证单次路由/判别调用、完整行均匀语义权重与参数拆组。
    state = args["missing_mask"]
    full = state == 2
    batch = dict(args, **extras)
    batch["neighbor_text_mask"] = torch.ones_like(args["r_t_list"][..., 0], dtype=torch.bool)
    batch["attention_mask"] = args["attention_mask"].clone()
    batch["attention_mask"][:, -1] = 0
    rec_calls, cls_calls, rdcp_calls = [], [], []
    def record_weights(*a, **kw):
        weights = original_weights(*a, **kw)
        cls_calls.append(weights)
        return weights

    original_weights = case.roles.neighbor_weights
    hooks = [gen.router.register_forward_hook(lambda _, x, y: rec_calls.append(y))
             for gen in (case.generator_t, case.generator_i)]
    hooks.append(head.register_forward_hook(lambda _, x, y: rdcp_calls.append((x, y))))
    case.train()
    with patch.object(case.roles, "neighbor_weights", side_effect=record_weights):
        out = case(**batch, return_missing_prediction=True)
    for hook in hooks:
        hook.remove()
    assert len(rec_calls) == len(cls_calls) == 2 and len(rdcp_calls) == 1
    inputs, _ = rdcp_calls[0]
    _, _, semantic, discriminative = inputs
    for j, weights in enumerate(rec_calls):
        for branch in (0, 1):
            torch.testing.assert_close(semantic[state == j, branch], weights)
    torch.testing.assert_close(discriminative[:, 0], cls_calls[0][:, 0])
    torch.testing.assert_close(discriminative[~full, 1], cls_calls[0][~full, 0])
    torch.testing.assert_close(discriminative[full, 1], cls_calls[1][:, 0])
    torch.testing.assert_close(semantic[full], torch.full_like(semantic[full], 1 / semantic.size(-1)))
    case.zero_grad()
    out["output"].square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
    assert head.role_token_scale.grad.abs().sum() > 0 and head.modal_state_logits.grad.abs().sum() > 0

    opt_rdcp, _ = get_optim(10, case, 1e-3, 5e-5, roles_lr_scale=0.1, roles_weight_decay=0.05,
                            rdcp_lr_scale=0.1, rdcp_weight_decay=0.05, rdcp_adapter_only=True)
    assert len(opt_rdcp.param_groups) == 3 and opt_rdcp.param_groups[2]["lr"] == 1e-4
    adapter_ids = {id(p) for p in opt_rdcp.param_groups[2]["params"]}
    assert id(head.role_token_scale) in adapter_ids and id(head.modal_state_logits) in adapter_ids
    assert id(head.q_proj.weight) not in adapter_ids
    print("PASS RDCP: role-differential SAIM prompter, clean dual-stream readout, frozen pooler, gradient isolation & adapter grouping")


def check_offline():
    check_canc()
    check_attention_mask()
    # 小型 ViLT 走实际 REDEEM 前向，无需下载权重；邻居标签刻意混合，避免梯度天然为零。
    def build(**overrides):
        torch.manual_seed(2026)
        cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_hidden_layers=1, vocab_size=32, image_size=16, patch_size=8,
                         position_embedding_type="none")  # 仓库绝对位置插值只支持 768 维
        kwargs = dict(cross_role=True, missing_type="both", cross_role_dropout=0.2, prompt_len=2)
        kwargs.update(overrides)
        return redeem(ViltModel(cfg), "hatememes", 4, 5, device="cpu", prompt_pos=0,
                      dropout_rate=0.2, k=3, hs=16, **kwargs)

    default = build()
    def opt(model, **overrides):
        return get_optim(10, model, lr=.001, weight_decay=.01, **overrides)

    baseline = build(cross_role=False)
    for model, kwargs in ((default, {}), (baseline, {}), (baseline, dict(roles_lr_scale=.4, roles_weight_decay=.05))):
        groups = opt(model, **kwargs)[0].param_groups
        assert len(groups) == 1 and groups[0]["lr"] == .001 and groups[0]["weight_decay"] == .01
        assert list(map(id, groups[0]["params"])) == list(map(id, model.parameters()))
    for scale, decay in ((.5, None), (1., 0.), (.5, .02)):
        optimizer, scheduler = opt(default, roles_lr_scale=scale, roles_weight_decay=decay)
        base, roles = optimizer.param_groups
        for group, prefix in ((base, False), (roles, True)):
            assert {id(p) for p in group["params"]} == {
                id(p) for name, p in default.named_parameters() if p.requires_grad and name.startswith("roles.") == prefix}
        assert (base["lr"], base["weight_decay"]) == (.001, .01)
        assert (roles["lr"], roles["weight_decay"]) == (.001 * scale, .01 if decay is None else decay)
        optimizer.step()
        scheduler.step()
        assert roles["lr"] == base["lr"] * scale
    for kwargs in (dict(roles_lr_scale=0), dict(roles_lr_scale=-1), dict(roles_weight_decay=-.1)):
        try:
            opt(default, **kwargs)
        except ValueError as exc:
            assert next(iter(kwargs)) in str(exc)
        else:
            raise AssertionError("Invalid optimizer configuration accepted")
    print("PASS roles optimizer: single-group compatibility, membership, decay, scaled LR schedule")

    features = [torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 5, 16), torch.randn(4, 5, 16)]
    ref = default.eval().roles
    q = ref.label_q(ref.joint(*features[:2]))[:, None]
    k = ref.label_k(ref.joint(*features[2:]))
    original = (q @ k.transpose(1, 2) * q.size(-1) ** -0.5).softmax(-1)
    torch.testing.assert_close(ref.neighbor_weights(*features), original, rtol=0, atol=0)
    for invalid in (dict(cross_role_attn_temp=0), dict(cross_role_attn_temp=-.1),
                    dict(cross_role_attn_temp=.5, cross_role=False)):
        try:
            build(**invalid)
        except ValueError as exc:
            assert "cross_role_attn_temp" in str(exc)
        else:
            raise AssertionError("Invalid cosine attention configuration accepted")
    unit_q = torch.nn.functional.normalize(q, dim=-1)
    unit_k = torch.nn.functional.normalize(k, dim=-1)
    cosine = ((unit_q @ unit_k.transpose(1, 2)) / .5).softmax(-1)
    head = build(cross_role_attn_temp=.5).eval().roles
    head.load_state_dict(ref.state_dict(), strict=True)
    w = head.neighbor_weights(*features)
    torch.testing.assert_close(w, cosine, rtol=0, atol=0)
    w[..., 0].sum().backward()
    for projection in (head.label_q, head.label_k):
        grad = projection.weight.grad
        assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
    print("PASS cosine attention: exact reference, temperature guards and gradients")

    model = build()
    group_sizes = []
    hooks = [gen.register_forward_pre_hook(lambda _, inputs: group_sizes.append(len(inputs[0])))
             for gen in (model.generator_t, model.generator_i)]
    for masks in ([0], [1], [2], [2, 0, 1, 2]):
        n = len(masks)
        mask = torch.tensor(masks)
        args = dict(input_ids=torch.randint(0, 32, (n, 4)), token_type_ids=torch.zeros(n, 4).long(),
                    attention_mask=torch.ones(n, 4).long(), pixel_values=torch.randn(n, 3, 16, 16),
                    pixel_mask=torch.ones(n, 16, 16).long(), missing_mask=mask,
                    r_l_list=torch.tensor([[0, 1, 0]] * n), r_i_list=torch.randn(n, 3, 5, 16),
                    r_t_list=torch.randn(n, 3, 4, 16))
        model.zero_grad(set_to_none=True)
        group_sizes.clear()
        out = model(**args, return_missing_prediction=True)
        assert group_sizes == [masks.count(0), masks.count(1)]
        assert out["output"].isfinite().all() and out["cls_effective_k"].shape == (n,)
        assert out["rec_effective_k"].shape == (masks.count(0) + masks.count(1),)
        for metric in ("rec_effective_k", "cls_effective_k"):
            assert out[metric].isfinite().all()
        preds = out.pop("missing_prediction")
        assert preds["text"].shape == (masks.count(0), 4, 16)
        assert preds["image"].shape == (masks.count(1), 5, 16)
        compute_loss(torch.arange(n) % 2, "hatememes", **out).backward()
        for state, gen in enumerate((model.generator_t, model.generator_i)):
            if state not in masks:
                # 空组应与稠密掩码实现一样得到零梯度，而非 None。
                assert all(p.grad is not None and not p.grad.count_nonzero() for p in gen.parameters())
        grads = [p.grad for p in model.roles.parameters()]
        assert all(g is not None and g.isfinite().all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)

    for hook in hooks:
        hook.remove()
    print("PASS both: reconstruction groups, forward/backward, effective K")

    # 旧版直接向原始掩码前拼接提示位，不把重建槽有效位写回 ViLT。
    padded = dict(args, attention_mask=args["attention_mask"].clone())
    padded["attention_mask"][:, -1] = 0
    for case in (baseline, model):
        attention = case.encoder_layer[0].attention.attention
        with torch.no_grad(), patch.object(attention, "forward", wraps=attention.forward) as call:
            case.eval()(**padded)
        seen = call.call_args.args[1]
        expected = torch.ones((n, 1 + 2 * case.prompt_len + 4 + 5), dtype=torch.bool)
        expected[:, 1 + 2 * case.prompt_len + 3] = False
        assert torch.equal(seen, expected)
    print("PASS baseline/RDNW: original embedding mask with prompt prefix")

    # 两路标签故意相反，若误用了 i2i 标签或串行排名对齐，均值断言会失败。
    dual = build(complete_label_source="dual_fusion").eval()
    torch.nn.init.zeros_(dual.roles.label_q.weight)
    torch.nn.init.zeros_(dual.roles.label_q.bias)
    args["r_l_list"] = torch.zeros(n, 3, dtype=torch.long)
    full = mask == 2
    c = int(full.sum())
    extras = dict(paired_text_mean=torch.randn(c, 3, 16), t2t_labels=torch.ones(c, 3).long(),
                  t2t_image_mean=torch.randn(c, 3, 16), t2t_text_mean=torch.randn(c, 3, 16))
    prompts = []
    hook = dual.classifier.register_forward_pre_hook(lambda _, x: prompts.append(x[0][:, -16:]))
    out = dual(**args, **extras)
    hook.remove()
    expected = dual.label_enhanced[0].expand(n, -1).clone()
    expected[full] = dual.label_enhanced.mean(0)
    torch.testing.assert_close(prompts[0], expected)
    torch.testing.assert_close(out["cls_effective_k"], torch.full((n,), 3.))
    assert torch.equal(out["cls_mixed_labels"], full)
    out["output"].sum().backward()
    # 两路有效 K 分别为 3 和 1 时，完整行应为 2，缺失行仍为 3。
    routes = [torch.full((n, 1, 3), 1/3), torch.tensor([[[1., 0., 0.]]]).expand(c, -1, -1)]
    with patch.object(dual, "_label_weights", side_effect=routes):
        out = dual(**args, **extras)
    torch.testing.assert_close(out["cls_effective_k"], 3. - full.float())
    assert torch.equal(out["evidence_missing_mask"], ~full)
    print("PASS complete dual fusion: 50/50 prompts, missing rows, effective K")

    # 不等大的 batch 和样本组：缺失组 (1+1+4)/3=2，完整组 9，总值 5.5。
    stats, logger = NeighborStats(), Mock()
    for mask_values, ks in (([True, True], [1., 1.]), ([False, True], [9., 4.])):
        missing, cls = torch.tensor(mask_values), torch.tensor(ks)
        stats.update(dict(evidence_missing_mask=missing, cls_effective_k=cls, rec_effective_k=cls[missing]),
                     dict(r_l_list=torch.tensor([[0, 1], [1, 0]])))
        stats.log(logger, "test")
        message = logger.info.call_args.args[0]
        if all(mask_values):
            assert "cls_effective_k=1.000" in message and "cls_effective_k_complete=N/A" in message
    for field in ("cls_effective_k=5.500", "cls_effective_k_missing=2.000 (n=3)",
                  "cls_effective_k_complete=9.000 (n=1)", "cls_effective_k_mixed_labels=5.500",
                  "rec_effective_k_missing=2.000 (n=3)"):
        assert field in message
    print("PASS effective K: separate split-wide group means, empty group and balanced total")

    # 使用标签不一致的邻居，确认分类损失能传回 FiLM；零初始化不能改变消融起点。
    args["r_l_list"] = torch.tensor([[0, 1, 0]] * n)
    extras["t2t_labels"] = torch.tensor([[1, 0, 1]] * c)
    for source in ("i2i", "dual_fusion"):
        ref = build(complete_label_source=source)
        film = build(complete_label_source=source, cross_role_state_film=True)
        pairs = extras if source == "dual_fusion" else {"paired_text_mean": extras["paired_text_mean"]}
        torch.manual_seed(123)
        with torch.no_grad():
            expected = ref(**args, **pairs)
        torch.manual_seed(123)
        actual = film(**args, **pairs)
        for key in ("output", "cls_effective_k", "rec_effective_k"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        compute_loss(torch.arange(n) % 2, "hatememes", **actual).backward()
        grad = film.roles.state_film.grad
        assert grad is not None and grad.isfinite().all()
        assert grad.abs().sum(1).nonzero().flatten().tolist() == [0, 1, 2]
    print("PASS post-fuse FiLM: initial identity and state gradients for i2i/dual_fusion")
    check_rdcp(build, args, extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Run lightweight RDNW regression checks")
    if parser.parse_args().offline:
        check_offline()
        raise SystemExit(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    collator = Collator(128)
    for mode, roles in (("both", False), ("both", True), ("text", True), ("image", True)):
        check(mode, roles, device, collator)
