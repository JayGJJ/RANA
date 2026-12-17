"""PYTHONPATH=src python src/scripts/smoke_cross_datasets.py (uses a temporary miniature bank)."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from PIL import Image

from model import RANA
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
            neighbors = ["train2", "valid1" if mm else "train1", "train0"]
            rows.append(dict(item_id=x, text=("some text " * (i+1)).strip(), label=labels[x],
                             i2i_id_list=neighbors, t2t_id_list=neighbors[::-1],
                             q_i=[1., i], q_t=[2. - i, 1.],
                             i2i_label_list=[labels[n] for n in neighbors],
                             t2t_label_list=[labels[n] for n in neighbors[::-1]]))
        pd.DataFrame(rows).to_pickle(root / (s + ".pkl"))
    for table, states in (("single", [0, 1, 0]), ("both", [2, 0, 1])):
        dest = Path("dataset/missing_table") / table / name
        dest.mkdir(parents=True)
        pd.DataFrame(dict(item_id=ids, missing_mask_7=states * len(splits))).to_pickle(dest / "missing_table.pkl")


def check(name, mode, rdnw, collator, canc=False, prompter_mode="saim", source="dual_fusion",
          weighting="role"):
    opts = dict(dataset_name=name, missing_type=mode, k=2, max_text_len=8, max_image_len=5,
                rdnw=rdnw, rdnw_state_film=rdnw, prompter_mode=prompter_mode,
                complete_label_source=source if rdnw else "i2i", canc=canc,
                rccp_query_weighting=weighting)
    cfg = ViltConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                     image_size=16, patch_size=8, position_embedding_type="none")
    model = RANA(ViltModel(cfg), **opts, hs=16, device="cpu", prompt_pos=0, prompt_len=2, dropout_rate=.2)
    for train in (True, False):
        ds = get_dataset(**opts, model_name="rana", split="train" if train else "test",
                         clean_reconstruction=True, missing_rate=.7)
        rows = [ds[i] for i in range(len(ds))]
        # 验证模态路由及最终顺序，标签和加载的 token 都要来自同一候选。
        for i, row in enumerate(rows):
            mid = "valid1" if name == "mmimdb" else "train1"
            if canc and train:
                for ch in ("i2i", "t2t"):
                    if (ch == "i2i" and ds._missing(i) == "image") or (ch == "t2t" and ds._missing(i) == "text"):
                        continue
                    assert ds.id_list[i] not in ds._neighbors(i, ch)[0]
            if train:
                continue
            # 第 1 行（从 0 开始）两路融合后均交换前两项；其余行名次和打平时沿用粗排。
            a = [mid, "train2"] if canc and i == 1 else ["train2", mid]
            b = [mid, "train0"] if canc and i == 1 else ["train0", mid]
            missing = (None, "text", "image")[i] if mode == "both" else (None if i == 1 else mode)
            primary = b if missing == "image" else a
            text_ids = primary if missing or (rdnw and source == "i2i") else b
            for mod, ids in (("image", primary), ("text", text_ids)):
                expected = [np.load(f"{ds.bank}/{mod}/{v}.npy") for v in ids]
                np.testing.assert_array_equal(row[f"r_{mod[0]}_list"], expected)
            label_ids = [int(v[-1]) for v in primary]
            actual = np.asarray(row["r_l_list"])
            assert (actual[:, :3].argmax(1) if name == "mmimdb" else actual).tolist() == label_ids
            if "t2t_labels" in row:
                actual = np.asarray(row["t2t_labels"])
                assert (actual[:, :3].argmax(1) if name == "mmimdb" else actual).tolist() == [int(v[-1]) for v in b]
        batch = collator(rows)
        if rdnw:
            for row in rows:
                if (mode == "both" and row["missing_mask"] == 1) or (mode == "image" and row["missing_mask"] == 0):
                    assert row["image"].getbbox() is None
            ci = next(i for i, r in enumerate(rows) if "paired_text" in r)
            texts = rows[ci]["t2t_texts" if source == "dual_fusion" else "neighbor_texts"]
            expected = collator.tokenizer(texts, padding="max_length", truncation=True,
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
            if rdnw:
                stats = NeighborStats()
                stats.update(out, batch)
                assert stats.totals.isfinite().all() and stats.totals[-1] == 2
                if "cls_mixed_labels" in out:
                    assert out["cls_mixed_labels"].shape == (3,) and out["cls_mixed_labels"].all()
                for key, n in (("cls_effective_k", 3), ("rec_effective_k", 2)):
                    assert out[key].shape == (n,) and out[key].isfinite().all()
                    assert (out[key] <= opts["k"]).all()
            if train:
                mse = clean_reconstruction_loss(out.pop("missing_prediction"), targets, tm)
                assert mse.isfinite() and mse > 0
                out["recon_loss"] = mse
                loss = compute_loss(y, name, **out)
                assert loss.isfinite()
                loss.backward()
                head = model.prompter
                assert all(p.grad is not None and p.grad.isfinite().all() for p in head.parameters())
                assert head.linear_out.weight.grad.norm() > 0
                if prompter_mode == "rccp":
                    assert head.query_weighting == weighting
                    assert (head.role_queries.grad.norm(dim=-1) > 0).all()
                if rdnw:
                    grad = model.rdnw.state_film.grad
                    assert grad is not None and grad.isfinite().all()
                    active = {"text": [0, 2], "image": [1, 2], "both": [0, 1, 2]}[mode]
                    assert grad.abs().sum(1).nonzero().flatten().tolist() == active
            else:
                assert all(v is None for v in targets.values())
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
    variant = f"rccp weighting={weighting}" if prompter_mode == "rccp" else prompter_mode
    print(f"PASS {name} {mode} rdnw={rdnw} canc={canc} {variant} "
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
                    for rdnw in (False, True):
                        for canc in (False, True):
                            check(name, mode, rdnw, collator, canc)
                            if rdnw:
                                check(name, mode, rdnw, collator, canc, "rccp")
                                check(name, mode, rdnw, collator, canc, "rccp", "i2i")
                    check(name, mode, True, collator, True, "rccp", weighting="uniform")
                    check(name, mode, True, collator, True, "rccp", "i2i", weighting="uniform")
        finally:
            os.chdir(cwd)
