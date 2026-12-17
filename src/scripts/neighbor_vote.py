"""从 RANA 根目录运行：PYTHONPATH=src python src/scripts/neighbor_vote.py data_para.missing_type=both"""
import numpy as np
import torch
from omegaconf import OmegaConf

from utils.core_tools import get_dataset, get_evaluator


def vote_logits(ds, dual):
    # 直接读取已选邻居，不加载图像、ViLT 或重建目标。单路重复一次以保持等长。
    votes = []
    for i in range(len(ds)):
        missing = ds._missing(i)
        first = ds._neighbors(i, "t2t" if missing == "image" else "i2i")[1]
        second = ds._neighbors(i, "t2t")[1] if dual and missing is None else first
        if len(first) != ds.k or len(second) != ds.k:
            raise ValueError(f"Expected {ds.k} neighbors per channel for {ds.id_list[i]}")
        votes.append(list(first) + list(second))
    votes = torch.as_tensor(np.asarray(votes))
    # 现有评估器接收 logits；多标签独立投票，单标签按类别计票。
    if ds.dataset_name == "mmimdb":
        return torch.logit(votes.float().mean(1), eps=1e-7)
    counts = torch.zeros(len(ds), 2 if ds.dataset_name == "hatememes" else 101)
    counts.scatter_add_(1, votes.long(), torch.ones_like(votes, dtype=counts.dtype))
    return counts.clamp_min(torch.finfo(counts.dtype).tiny).log()


if __name__ == "__main__":
    cfg = OmegaConf.merge(OmegaConf.load("src/config/rana_config.yaml"), OmegaConf.from_cli())
    data = cfg.data_para
    dual = cfg.model_para.complete_label_source == "dual_fusion"
    splits = ("test",) if data.dataset_name == "food101" else ("valid", "test")
    print(f"Neighbor Voting: {data.dataset_name} {data.missing_type} rate={data.missing_rate} "
          f"k={data.k} canc={data.canc} source={cfg.model_para.complete_label_source}")
    for split in splits:
        ds = get_dataset(model_name=cfg.model_para.model_name, split=split, **data)
        evaluator = get_evaluator(data.dataset_name, "cpu")
        evaluator.update(vote_logits(ds, dual), torch.as_tensor(np.asarray(ds.label_list)))
        results = {key: round(value.item(), 6) for key, value in evaluator.compute().items()}
        print(f"{split} (n={len(ds)}): {results}")
