"""从 RANA 根目录运行：PYTHONPATH=src python src/scripts/smoke_hatememes_both.py"""
import argparse
from unittest.mock import Mock, patch
import numpy as np
import pandas as pd
import torch

from canc import CANC
from model import RANA, RCCP, RDNW
from model.vilt import ViltConfig, ViltModel
from utils.config_compat import canonical_args
from utils.core_tools import Collator, compute_loss, get_dataset, get_optim, load_model
from utils.trainer import NeighborStats, clean_reconstruction_loss


def check(mode, rdnw, device, collator):
    config = dict(dataset_name="hatememes", model_name="rana", missing_type=mode,
                  missing_rate=0.7, k=2, max_text_len=128, max_image_len=145,
                  prompt_pos=0, prompt_len=2, dropout_rate=0.2,
                  rdnw=rdnw, rdnw_dropout=0.2, device=device)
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
            if rdnw:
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
                if rdnw:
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
                            grad = next(gen.candidate_projectors.parameters()).grad
                            assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
        print(f"PASS {mode=} {rdnw=} {split=}", flush=True)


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


@torch.no_grad()
def check_prompt_masks(head):
    # 文本有效长度为 3、1、0，后半段全是 padding。结果应等价于去除 padding 后再池化。
    images = torch.randn(3, 2, 5, 16)
    texts = torch.randn(3, 2, 8, 16)
    mask = torch.arange(8) < torch.tensor([[3, 1], [1, 0], [0, 0]])[..., None]
    i = head(texts, images, query_mask=mask)
    t = head(images, texts, key_mask=mask)
    for b, length in enumerate((3, 1)):
        q = torch.stack([texts[b, mask[b, :, j], j].mean(0) for j in range(length)])
        torch.testing.assert_close(i[b], head(q[None, None], images[b:b+1])[0])
        ref = [head(images[b:b+1], x[m][None, None])[0] for x, m in zip(texts[b], mask[b]) if m.any()]
        torch.testing.assert_close(t[b], torch.stack(ref).mean(0))
    assert not i[2].count_nonzero() and not t[2].count_nonzero()
    empty = head(torch.zeros_like(texts), images, query_mask=mask)
    assert (i[:2] - empty[:2]).norm(dim=-1).min() > 0
    print("PASS SAIM: compact valid queries, masked keys, short and empty texts")


def check_role_queries(head, uniform):
    images = torch.randn(2, 3, 5, 16)
    texts = torch.randn(2, 3, 8, 16)
    sources = torch.randn(2, 2, 3, 16, requires_grad=True)
    alpha = torch.rand(2, 2, 3).softmax(-1).requires_grad_()
    beta = torch.rand(2, 2, 3).softmax(-1).requires_grad_()
    prompts = torch.stack(head(images, texts, sources, alpha, beta), dim=1)
    with torch.no_grad():
        # 验证角色权重只用于构造 Q，K/V 不加 key_mask，输出端只做等权平均。
        for b in range(2):
            for m, neighbors in enumerate((images[b], texts[b])):
                weights = torch.stack((alpha[b, m], beta[b, m]))
                query = head.role_queries[m] + weights @ sources[b, m]
                ref = [head.linear_out(head._attend(query[None], x[None, None]))[0, 0] for x in neighbors]
                torch.testing.assert_close(prompts[b, m], torch.stack(ref).mean(0))
        for role, (a, c) in enumerate(((alpha.flip(2), beta), (alpha, beta.flip(2)))):
            changed = torch.stack(head(images, texts, sources, a, c), dim=1)
            torch.testing.assert_close(changed[:, :, 1-role], prompts[:, :, 1-role])
            assert not torch.allclose(changed[:, :, role], prompts[:, :, role])
        eq = torch.full_like(alpha, 1 / 3)
        torch.testing.assert_close(uniform(images, texts, sources, alpha, beta),
                                   head(images, texts, sources, eq, eq))
        perm = [1, 2, 0]
        permuted = head(images[:, perm], texts[:, perm], sources[:, :, perm],
                        alpha[:, :, perm], beta[:, :, perm])
        torch.testing.assert_close(torch.stack(permuted, dim=1), prompts)
    prompts.square().mean().backward()
    assert alpha.grad is None and beta.grad is None and sources.grad.norm() > 0
    print("PASS RCCP: independent role queries, uniform control, unmasked keys, permutation and weight isolation")


def check_rccp(build, args, extras):
    for invalid in (
        dict(prompter_mode="other"),
        dict(prompter_mode="rccp", rdnw=False),
        dict(prompter_mode="rccp", prompt_len=1),
        dict(prompter_mode="rccp", rccp_query_weighting="invalid"),
    ):
        try:
            build(**invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid RCCP configuration accepted: {invalid}")

    opts = dict(complete_label_source="dual_fusion", rdnw_state_film=True, rdnw_attn_temp=1.)
    saim = build(**opts).eval()
    rng_after_init = torch.random.get_rng_state()
    check_prompt_masks(saim.prompter)
    uniform = build(**opts, prompter_mode="rccp", rccp_query_weighting="uniform").eval()
    assert torch.equal(torch.random.get_rng_state(), rng_after_init)
    case = build(**opts, prompter_mode="rccp").eval()
    assert isinstance(case.rdnw, RDNW) and isinstance(case.prompter, RCCP)
    assert torch.equal(torch.random.get_rng_state(), rng_after_init)
    torch.testing.assert_close(case.state_dict(), uniform.state_dict(), rtol=0, atol=0)
    # 模拟旧版权重（roles + router + experts），确认严格加载完整迁移所有重命名参数。
    legacy = {
        k.replace("rdnw.", "roles.", 1)
         .replace(".completion_head.", ".router.", 1)
         .replace(".candidate_projectors.", ".experts.", 1): v
        for k, v in uniform.state_dict().items()
    }
    with torch.no_grad():
        case.rdnw.label_q.weight.zero_()
        case.generator_t.completion_head.linear_rem.weight.zero_()
        case.generator_t.candidate_projectors[0][0].weight.zero_()
    case.load_state_dict(legacy, strict=True)
    torch.testing.assert_close(case.state_dict(), uniform.state_dict(), rtol=0, atol=0)
    print("PASS RANA: strict checkpoint migration")
    shared = case.state_dict()
    assert shared.pop("prompter.role_queries").shape == (2, 2, 16)
    torch.testing.assert_close(shared, saim.state_dict(), rtol=0, atol=0)
    head = case.prompter
    check_role_queries(head, uniform.prompter)

    # 真实混合 batch：验证单次路由/判别调用、完整行均匀语义权重与参数拆组。
    state = args["missing_mask"]
    full = state == 2
    batch = dict(args, **extras)
    batch["neighbor_text_mask"] = torch.ones_like(args["r_t_list"][..., 0], dtype=torch.bool)
    batch["neighbor_text_mask"][:, :, -1] = False
    batch["attention_mask"] = args["attention_mask"].clone()
    batch["attention_mask"][:, -1] = 0
    # 三组只改变提示器，不改变重建、邻居权重或标签融合。
    with torch.no_grad():
        torch.manual_seed(7)
        ref = saim(**batch, return_missing_prediction=True)
        for model in (uniform, case):
            torch.manual_seed(7)
            actual = model(**batch, return_missing_prediction=True)
            for key in ref.keys() - {"output"}:
                torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0)

    rec_calls, cls_calls, rccp_calls = [], [], []
    def record_weights(*a, **kw):
        weights = original_weights(*a, **kw)
        cls_calls.append(weights)
        return weights

    original_weights = case.rdnw.neighbor_weights
    hooks = [gen.completion_head.register_forward_hook(lambda _, x, y: rec_calls.append(y))
             for gen in (case.generator_t, case.generator_i)]
    hooks.append(head.register_forward_hook(lambda _, x, y: rccp_calls.append((x, y))))
    case.train()
    with patch.object(case.rdnw, "neighbor_weights", side_effect=record_weights):
        out = case(**batch, return_missing_prediction=True)
    for hook in hooks:
        hook.remove()
    assert len(rec_calls) == len(cls_calls) == 2 and len(rccp_calls) == 1
    inputs, _ = rccp_calls[0]
    images, texts, sources, semantic, discriminative = inputs
    torch.testing.assert_close(sources[~full, 0], texts[~full, :, :-1].mean(2))
    torch.testing.assert_close(sources[~full, 1], images[~full].mean(2))
    torch.testing.assert_close(sources[full, 0], batch["paired_text_mean"])
    torch.testing.assert_close(sources[full, 1], batch["t2t_image_mean"])
    for j, weights in enumerate(rec_calls):
        for branch in (0, 1):
            torch.testing.assert_close(semantic[state == j, branch], weights)
    torch.testing.assert_close(discriminative[:, 0], cls_calls[0][:, 0])
    torch.testing.assert_close(discriminative[~full, 1], cls_calls[0][~full, 0])
    torch.testing.assert_close(discriminative[full, 1], cls_calls[1][:, 0])
    torch.testing.assert_close(semantic[full], torch.full_like(semantic[full], 1 / semantic.size(-1)))
    case.zero_grad()
    torch.nn.functional.cross_entropy(out["output"], torch.arange(len(state)) % 2).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
    assert (head.role_queries.grad.norm(dim=-1) > 0).all()
    assert case.prompter.linear_out.weight.grad.norm() > 0
    assert case.label_enhanced.grad.norm() > 0
    assert case.rdnw.label_q.weight.grad.norm() > 0
    for gen in (case.generator_t, case.generator_i):
        assert gen.completion_head.linear_rem.weight.grad.norm() > 0

    # 控制 ViLT patch 采样。只更改缺失行的隐藏输入，或邻居 padding，预测均不应变化。
    case.eval()
    with torch.no_grad():
        torch.manual_seed(7)
        layer = case.encoder_layer[0]
        with patch.object(layer, "forward", wraps=layer.forward) as call:
            ref = case(**batch, return_missing_prediction=True)
        assert call.call_count == 1
        for key, rows in (("pixel_values", state == 1), ("input_ids", state == 0),
                          ("r_t_list", ~batch["neighbor_text_mask"])):
            changed = batch[key].clone()
            changed[rows] = 100. if key != "input_ids" else (changed[rows] + 1) % 32
            torch.manual_seed(7)
            actual = case(**dict(batch, **{key: changed}), return_missing_prediction=True)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)

    opt_rccp, _ = get_optim(10, case, 1e-3, 5e-5, rdnw_lr_scale=0.1, rdnw_weight_decay=0.05)
    assert len(opt_rccp.param_groups) == 2
    base_ids = {id(p) for p in opt_rccp.param_groups[0]["params"]}
    assert {id(p) for p in head.parameters()} <= base_ids
    print("PASS RCCP: aligned dual neighborhoods, original routing, gradients and single-pass isolation")


def check_offline():
    legacy = ["--config-name=redeem_config", "model_para.cross_role=true",
              "model_para.prompter_mode=rdcp", "model_para.rdcp_query_weighting=role",
              "optim_para.roles_lr_scale=0.1", "save_path=checkpoints/rdcp"]
    expected = ["--config-name=rana_baseline", "model_para.rdnw=true",
                "model_para.prompter_mode=rccp", "model_para.rccp_query_weighting=role",
                "optim_para.rdnw_lr_scale=0.1", "save_path=checkpoints/rdcp"]
    assert canonical_args(legacy) == canonical_args(expected) == expected
    print("PASS RANA: CLI aliases and unchanged output path")
    check_canc()
    check_attention_mask()
    # 小型 ViLT 走实际 RANA 前向，无需下载权重；邻居标签刻意混合，避免梯度天然为零。
    def build(**overrides):
        torch.manual_seed(2026)
        cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_attention_heads=2,
                         num_hidden_layers=1, vocab_size=32, image_size=16, patch_size=8,
                         position_embedding_type="none")  # 仓库绝对位置插值只支持 768 维
        kwargs = dict(rdnw=True, missing_type="both", rdnw_dropout=0.2, prompt_len=2)
        kwargs.update(overrides)
        return RANA(ViltModel(cfg), "hatememes", 4, 5, device="cpu", prompt_pos=0,
                    dropout_rate=0.2, k=3, hs=16, **kwargs)

    default = build()
    def opt(model, **overrides):
        return get_optim(10, model, lr=.001, weight_decay=.01, **overrides)

    baseline = build(rdnw=False)
    for model, kwargs in ((default, {}), (baseline, {}), (baseline, dict(rdnw_lr_scale=.4, rdnw_weight_decay=.05))):
        groups = opt(model, **kwargs)[0].param_groups
        assert len(groups) == 1 and groups[0]["lr"] == .001 and groups[0]["weight_decay"] == .01
        assert list(map(id, groups[0]["params"])) == list(map(id, model.parameters()))
    for scale, decay in ((.5, None), (1., 0.), (.5, .02)):
        optimizer, scheduler = opt(default, rdnw_lr_scale=scale, rdnw_weight_decay=decay)
        base, rdnw = optimizer.param_groups
        for group, prefix in ((base, False), (rdnw, True)):
            assert {id(p) for p in group["params"]} == {
                id(p) for name, p in default.named_parameters() if p.requires_grad and name.startswith("rdnw.") == prefix}
        assert (base["lr"], base["weight_decay"]) == (.001, .01)
        assert (rdnw["lr"], rdnw["weight_decay"]) == (.001 * scale, .01 if decay is None else decay)
        optimizer.step()
        scheduler.step()
        assert rdnw["lr"] == base["lr"] * scale
    for kwargs in (dict(rdnw_lr_scale=0), dict(rdnw_lr_scale=-1), dict(rdnw_weight_decay=-.1)):
        try:
            opt(default, **kwargs)
        except ValueError as exc:
            assert next(iter(kwargs)) in str(exc)
        else:
            raise AssertionError("Invalid optimizer configuration accepted")
    print("PASS RDNW optimizer: single-group compatibility, membership, decay, scaled LR schedule")

    features = [torch.randn(4, 16), torch.randn(4, 16), torch.randn(4, 5, 16), torch.randn(4, 5, 16)]
    ref = default.eval().rdnw
    q = ref.label_q(ref.joint(*features[:2]))[:, None]
    k = ref.label_k(ref.joint(*features[2:]))
    original = (q @ k.transpose(1, 2) * q.size(-1) ** -0.5).softmax(-1)
    torch.testing.assert_close(ref.neighbor_weights(*features), original, rtol=0, atol=0)
    for invalid in (dict(rdnw_attn_temp=0), dict(rdnw_attn_temp=-.1),
                    dict(rdnw_attn_temp=.5, rdnw=False)):
        try:
            build(**invalid)
        except ValueError as exc:
            assert "rdnw_attn_temp" in str(exc)
        else:
            raise AssertionError("Invalid cosine attention configuration accepted")
    unit_q = torch.nn.functional.normalize(q, dim=-1)
    unit_k = torch.nn.functional.normalize(k, dim=-1)
    cosine = ((unit_q @ unit_k.transpose(1, 2)) / .5).softmax(-1)
    head = build(rdnw_attn_temp=.5).eval().rdnw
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
        grads = [p.grad for p in model.rdnw.parameters()]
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
    torch.nn.init.zeros_(dual.rdnw.label_q.weight)
    torch.nn.init.zeros_(dual.rdnw.label_q.bias)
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
        film = build(complete_label_source=source, rdnw_state_film=True)
        pairs = extras if source == "dual_fusion" else {"paired_text_mean": extras["paired_text_mean"]}
        torch.manual_seed(123)
        with torch.no_grad():
            expected = ref(**args, **pairs)
        torch.manual_seed(123)
        actual = film(**args, **pairs)
        for key in ("output", "cls_effective_k", "rec_effective_k"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        compute_loss(torch.arange(n) % 2, "hatememes", **actual).backward()
        grad = film.rdnw.state_film.grad
        assert grad is not None and grad.isfinite().all()
        assert grad.abs().sum(1).nonzero().flatten().tolist() == [0, 1, 2]
    print("PASS post-fuse FiLM: initial identity and state gradients for i2i/dual_fusion")
    check_rccp(build, args, extras)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Run lightweight RDNW regression checks")
    if parser.parse_args().offline:
        check_offline()
        raise SystemExit(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    collator = Collator(128)
    for mode, rdnw in (("both", False), ("both", True), ("text", True), ("image", True)):
        check(mode, rdnw, device, collator)
