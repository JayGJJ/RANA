"""从 REDEEM 根目录运行：PYTHONPATH=src python src/scripts/smoke_hatememes_both.py"""
import numpy as np
import torch
import argparse
from unittest.mock import patch

from utils.core_tools import Collator, compute_loss, get_dataset, load_model
from utils.trainer import NeighborStats, clean_reconstruction_loss


def check(mode, roles, device, collator, state_film=False):
    config = dict(dataset_name="hatememes", model_name="redeem", missing_type=mode,
                  missing_rate=0.7, k=2, max_text_len=128, max_image_len=145,
                  prompt_pos=0, prompt_len=2, dropout_rate=0.2,
                  cross_role=roles, cross_role_dropout=0.2, cross_role_state_film=roles and state_film, device=device)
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
                if roles and state_film:
                    with patch.object(model.roles, "joint", wraps=model.roles.joint) as joint:
                        out = model(**batch, return_missing_prediction=train)
                    query, keys = joint.call_args_list
                    raw = [row["missing_mask"] for row in group]
                    expected = raw if mode == "both" else [
                        2 if m == 1 else int(mode == "image") for m in raw]
                    assert query.args[2].tolist() == expected and keys.kwargs["state"] == 2
                else:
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-film", action="store_true")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(2026)
    collator = Collator(128)
    for mode, roles in (("both", False), ("both", True), ("text", True), ("image", True)):
        check(mode, roles, device, collator, state_film=args.state_film)
