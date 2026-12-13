"""从 REDEEM 根目录运行：PYTHONPATH=src python src/scripts/smoke_hatememes_both.py"""
import argparse
from unittest.mock import Mock, patch
import numpy as np
import torch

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


def check_offline():
    # 小型 ViLT 走实际 REDEEM 前向，无需下载权重；邻居标签刻意混合，避免梯度天然为零。
    def build(**overrides):
        torch.manual_seed(2026)
        cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_hidden_layers=1, vocab_size=32, image_size=16, patch_size=8,
                         position_embedding_type="none")  # 仓库绝对位置插值只支持 768 维
        kwargs = dict(cross_role=True, missing_type="both", cross_role_dropout=0.2)
        kwargs.update(overrides)
        return redeem(ViltModel(cfg), "hatememes", 4, 5, device="cpu", prompt_pos=0,
                      prompt_len=2, dropout_rate=0.2, k=3, hs=16, **kwargs)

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

    # 两个完整行分别截短 i2i / t2t，缺失行只走自身可用的一路。
    im = torch.tensor([[1, 0, 0], [1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=torch.bool)
    tm = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 0, 0], [1, 0, 0]], dtype=torch.bool)
    data = dict(args, **extras, image_neighbor_mask=im, text_neighbor_mask=tm)
    masks = {"r_i_list": im, "r_t_list": tm, "paired_text_mean": im[full],
             "t2t_image_mean": tm[full], "t2t_text_mean": tm[full]}
    for key in masks:
        data[key] = data[key].detach().requires_grad_()
    out = dual(**data)
    torch.testing.assert_close(out["cls_effective_k"], torch.tensor([2., 2., 1., 2.]))
    out["output"].sum().backward()
    for key, valid in masks.items():
        grad = data[key].grad
        assert grad is not None and grad.isfinite().all() and not grad[~valid].count_nonzero()
    print("PASS QANC: per-route effective K and zero padding gradients")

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
