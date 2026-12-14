"""PYTHONPATH=src python src/scripts/smoke_cross_datasets.py (uses a temporary miniature bank)."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image

from model.redeem import redeem
from model.vilt import ViltConfig, ViltModel
from utils.core_tools import Collator, compute_loss, get_dataset, get_evaluator
from utils.trainer import NeighborStats, clean_reconstruction_loss


def fixture(name):
    mm = name == "mmimdb"
    root = Path("dataset") / name
    (root / "image").mkdir(parents=True)
    bank = Path("dataset/memory_bank") / name
    for mod in ("image", "text"):
        (bank / mod).mkdir(parents=True)
    splits = ("train", "valid", "test") if mm else ("train", "test")
    ids = [f"{s}{i}" for s in splits for i in range(3)]
    labels = {x: [int(j in (i % 3, 22)) for j in range(23)] if mm else i % 3 for i, x in enumerate(ids)}
    rng = np.random.default_rng(2026)
    for s in splits:
        rows = []
        for i in range(3):
            x = f"{s}{i}"
            Image.new("RGB", (16, 16), (50*i, 60, 70)).save(root / "image" / (x + (".jpeg" if mm else ".jpg")))
            # 测试行不写本样本真值，验证推理确实不依赖它。
            if s != "test":
                for mod, seq in (("image", 5), ("text", 8)):
                    np.save(bank / mod / (x + ".npy"), rng.standard_normal((seq, 16)).astype("float32"))
            neighbors = ["train0", "valid1" if mm else "train1"]
            rows.append(dict(item_id=x, text=("some text " * (i+1)).strip(), label=labels[x],
                             i2i_id_list=neighbors, t2t_id_list=neighbors[::-1],
                             i2i_sims_list=[1., .5], t2t_sims_list=[1., .9],
                             i2i_label_list=[labels[n] for n in neighbors],
                             t2t_label_list=[labels[n] for n in neighbors[::-1]]))
        pd.DataFrame(rows).to_pickle(root / (s + ".pkl"))
    for table, states in (("single", [0, 1, 0]), ("both", [2, 0, 1])):
        dest = Path("dataset/missing_table") / table / name
        dest.mkdir(parents=True)
        pd.DataFrame(dict(item_id=ids, missing_mask_7=states * len(splits))).to_pickle(dest / "missing_table.pkl")


def check(name, mode, roles, collator, adaptive=False, prompter_mode="saim", source="dual_fusion"):
    opts = dict(dataset_name=name, missing_type=mode, k=2, max_text_len=8, max_image_len=5,
                cross_role=roles, cross_role_state_film=roles, prompter_mode=prompter_mode,
                complete_label_source=source if roles else "i2i")
    if adaptive:
        opts["adaptive_k"] = dict(enabled=True, min_k=1, relative_threshold=.85)
    cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                     image_size=16, patch_size=8, position_embedding_type="none")
    model = redeem(ViltModel(cfg), **opts, hs=16, device="cpu", prompt_pos=0, prompt_len=2, dropout_rate=.2)
    for train in (True, False):
        ds = get_dataset(**opts, model_name="redeem", split="train" if train else "test",
                         clean_reconstruction=True, missing_rate=.7)
        if adaptive and train:
            for ch in ("i2i", "t2t"):
                ids, _, valid = ds._neighbors(0, ch)
                assert ds.id_list[0] not in ids and valid == [True, False]
        rows = [ds[i] for i in range(len(ds))]
        batch = collator(rows)
        if prompter_mode == "rdcp":
            ci = next(i for i, r in enumerate(rows) if "paired_text" in r)
            expected = collator.tokenizer(rows[ci]["t2t_texts"], padding="max_length", truncation=True,
                                          max_length=8, return_tensors="pt")["attention_mask"].bool()
            assert torch.equal(batch["neighbor_text_mask"][ci], expected)
            assert ("t2t_labels" in batch) == (source == "dual_fusion")
        batch["pixel_values"] = torch.nn.functional.interpolate(batch["pixel_values"], size=(16, 16))
        batch["pixel_mask"] = torch.ones(len(ds), 16, 16, dtype=torch.long)
        y = batch.pop("label")
        targets = {m: batch.pop(f"clean_{m}_target", None) for m in ("text", "image")}
        tm = batch.pop("target_mask", None)
        model.train(train)
        with torch.set_grad_enabled(train):
            torch.manual_seed(91)
            out = model(**batch, return_missing_prediction=train)
            z = out["output"]
            assert z.shape == (3, 23 if name == "mmimdb" else 101) and z.isfinite().all()
            if roles:
                stats = NeighborStats()
                stats.update(out, batch)
                assert stats.totals.isfinite().all() and stats.totals[-1] == 2
                if adaptive:
                    expected_mixed = []
                    ci = 0
                    for j, state in enumerate(batch["missing_mask"]):
                        labels = batch["r_l_list"][j][batch["image_neighbor_mask"][j]].tolist()
                        if source == "dual_fusion" and state == (2 if mode == "both" else 1):
                            labels += batch["t2t_labels"][ci][batch["text_neighbor_mask"][j]].tolist()
                            ci += 1
                        expected_mixed.append(any(label != labels[0] for label in labels))
                    assert out["cls_mixed_labels"].tolist() == expected_mixed
                elif "cls_mixed_labels" in out:
                    assert out["cls_mixed_labels"].shape == (3,) and out["cls_mixed_labels"].all()
                for key, n in (("cls_effective_k", 3), ("rec_effective_k", 2)):
                    assert out[key].shape == (n,) and out[key].isfinite().all()
            if train:
                mse = clean_reconstruction_loss(out.pop("missing_prediction"), targets, tm)
                assert mse.isfinite() and mse > 0
                out["recon_loss"] = mse
                loss = compute_loss(y, name, **out)
                assert loss.isfinite()
                loss.backward()
                if prompter_mode == "rdcp":
                    grads = [p.grad for p in model.rdcp.parameters()]
                    assert all(g is not None and g.isfinite().all() for g in grads)
                    assert model.rdcp.modal_state_logits.grad.abs().sum() > 0 and model.rdcp.role_token_scale.grad.abs().sum() > 0
                if roles:
                    grad = model.roles.state_film.grad
                    assert grad is not None and grad.isfinite().all()
                    active = {"text": [0, 2], "image": [1, 2], "both": [0, 1, 2]}[mode]
                    if not adaptive:  # 仅一个有效邻居时，softmax 恒为 1，梯度应为零。
                        assert grad.abs().sum(1).nonzero().flatten().tolist() == active
            else:
                assert all(v is None for v in targets.values())
                if adaptive:
                    im, tm = batch["image_neighbor_mask"], batch["text_neighbor_mask"]
                    complete = batch["missing_mask"] == (2 if mode == "both" else 1)
                    assert (im[complete].sum(1) == 1).all() and (tm[complete].sum(1) == 2).all()
                    assert torch.equal(im[~complete], tm[~complete])
                    # 改写所有被屏蔽的特征与标签，模型预测、重建和统计均不得改变。
                    changed = dict(batch)
                    for key, mask in (("r_i_list", im), ("r_t_list", tm), ("r_l_list", im),
                                      ("paired_text_mean", im[complete]), ("t2t_labels", tm[complete]),
                                      ("t2t_image_mean", tm[complete]), ("t2t_text_mean", tm[complete])):
                        if key in batch:
                            changed[key] = batch[key].clone()
                            changed[key][~mask] = 1 if "label" in key or key == "r_l_list" else 100
                    torch.manual_seed(91)
                    before = model(**batch, return_missing_prediction=True)
                    torch.manual_seed(91)
                    after = model(**changed, return_missing_prediction=True)
                    for key in ("output", "rec_effective_k", "cls_effective_k", "cls_mixed_labels"):
                        if key in before:
                            torch.testing.assert_close(before[key], after[key], atol=0, rtol=0)
                    for key, pred in before["missing_prediction"].items():
                        torch.testing.assert_close(pred, after["missing_prediction"][key], atol=0, rtol=0)
                    if roles:
                        limit = im.sum(1).float()
                        if source == "dual_fusion":
                            limit[complete] = .5 * (limit[complete] + tm[complete].sum(1))
                        assert (out["cls_effective_k"] <= limit + 1e-5).all()
                    # 所有邻居均入选时，应退化为原固定 K 计算。
                    fixed = {k: v for k, v in batch.items() if k not in ("image_neighbor_mask", "text_neighbor_mask")}
                    torch.manual_seed(91)
                    original = model(**fixed)["output"]
                    torch.manual_seed(91)
                    all_valid = model(**fixed, image_neighbor_mask=torch.ones_like(im),
                                      text_neighbor_mask=torch.ones_like(tm))["output"]
                    torch.testing.assert_close(all_valid, original)
                evaluator = get_evaluator(name, "cpu")
                for rows in (slice(0, 1), slice(1, 3)):
                    evaluator.update(z[rows], y[rows])
                metric = evaluator.compute()
                if name == "mmimdb":
                    positive = z.sigmoid() >= .5
                    assert set(metric) == {"f1_micro", "f1_sample"}
                    ref = 2 * (positive * y).sum() / (positive.sum() + y.sum()).clamp_min(1)
                    torch.testing.assert_close(metric["f1_micro"], ref)
                else:
                    torch.testing.assert_close(metric["accuracy"], (z.argmax(1) == y).float().mean())
    print(f"PASS {name} {mode} cross_role={roles} adaptive={adaptive} {prompter_mode} "
          f"{opts['complete_label_source']}", flush=True)


if __name__ == "__main__":
    torch.manual_seed(2026)
    collator = Collator(max_text_len=8)
    cwd = Path.cwd()
    with TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for name in ("mmimdb", "food101"):
                fixture(name)
                for mode in ("text", "image", "both"):
                    for roles in (False, True):
                        for adaptive in (False, True):
                            check(name, mode, roles, collator, adaptive)
                            if roles:
                                check(name, mode, roles, collator, adaptive, "rdcp")
                                check(name, mode, roles, collator, adaptive, "rdcp", "i2i")
        finally:
            os.chdir(cwd)
