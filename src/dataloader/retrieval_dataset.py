import numpy as np
import torch.utils.data
import os
import pandas as pd
from PIL import Image
from adaptive_k import construct_query_adaptive_neighborhood

class RetrievalDataset(torch.utils.data.Dataset):
    bank_splits = ("train", "valid")

    def __init__(self, split, max_text_len,  missing_type, missing_rate, k, **kargs):
        super().__init__()
        root = os.path.join("dataset", self.dataset_name)
        columns = ["item_id", "text", "label", "i2i_id_list", "t2t_id_list", "i2i_label_list", "t2t_label_list"]
        self.adaptive_k = kargs.get("adaptive_k") or {}
        self.qanc = self.adaptive_k.get("enabled", False)
        if self.qanc:
            columns += ["i2i_sims_list", "t2t_sims_list"]
        dataframe = pd.read_pickle(os.path.join(root, f"{split}.pkl"))
        if self.qanc and not set(columns[-2:]).issubset(dataframe.columns):
            raise ValueError(f"QANC requires i2i_sims_list and t2t_sims_list in {root}/{split}.pkl")
        dataframe = dataframe[columns]
        self.bank = f"dataset/memory_bank/{self.dataset_name}"
        if missing_type == "image" or missing_type == "text":
            missing_table = pd.read_pickle(f"dataset/missing_table/single/{self.dataset_name}/missing_table.pkl")
        elif missing_type == "both":
            missing_table = pd.read_pickle(f"dataset/missing_table/both/{self.dataset_name}/missing_table.pkl")
        self.k = k
        self.cross_role = kargs.get("cross_role", False)
        self.dual_labels = kargs.get("complete_label_source", "i2i") == "dual_fusion"
        self.need_t2t_pairs = self.dual_labels or kargs.get("prompter_mode") == "rdcp"
        if self.cross_role:
            self.bank_text = {}
            for part in self.bank_splits:
                bank = dataframe if part == split else pd.read_pickle(os.path.join(root, f"{part}.pkl"))[["item_id", "text"]]
                self.bank_text.update(zip(bank.item_id, bank.text))
        dataframe = pd.merge(dataframe, missing_table, on="item_id")
        self.clean_targets = split == "train" and kargs.get("clean_reconstruction", False)
        self.missing_type = missing_type
        self.max_text_len = max_text_len
        self.id_list = dataframe['item_id'].tolist()
        self.text_list = dataframe['text'].tolist()
        self.label_list = dataframe['label'].tolist()
        self.i2i_list = dataframe['i2i_id_list'].tolist()
        self.t2t_list = dataframe['t2t_id_list'].tolist()
        self.i2i_r_l_list_list = dataframe['i2i_label_list'].tolist()
        self.t2t_r_l_list_list = dataframe['t2t_label_list'].tolist()
        self.missing_mask_list = dataframe[f'missing_mask_{int(10 * missing_rate)}'].tolist()
        if self.qanc:
            self.scores = {ch: dataframe[f"{ch}_sims_list"].tolist() for ch in ("i2i", "t2t")}

    def _neighbors(self, index, channel):
        ids, labels = ((self.i2i_list, self.i2i_r_l_list_list) if channel == "i2i"
                       else (self.t2t_list, self.t2t_r_l_list_list))
        ids, labels = ids[index], labels[index]
        if not self.qanc:
            return ids[:self.k], labels[:self.k], None
        scores = self.scores[channel][index]
        if not len(ids) == len(labels) == len(scores):
            raise ValueError(f"Unaligned {channel} retrieval fields for {self.id_list[index]}")
        # 兼容仍包含自身的旧检索表：先同步过滤，再按剩余第一名设置相对阈值。
        keep = [j for j, item in enumerate(ids) if item != self.id_list[index]]
        sel = construct_query_adaptive_neighborhood(
            [ids[j] for j in keep], [labels[j] for j in keep], [scores[j] for j in keep],
            self.k, self.adaptive_k)
        return sel.ids, sel.labels, sel.mask

    def __getitem__(self, index):
        text = self.text_list[index]
        image = Image.open(fr'dataset/{self.dataset_name}/image/{self.id_list[index]}.{self.image_extension}').convert("RGB")

        # 单模态表的 0 表示该模态缺失；both 表为 0 缺文本、1 缺图像、2 完整。
        mask = self.missing_mask_list[index]
        missing = ("text", "image", None)[mask] if self.missing_type == "both" else (
            self.missing_type if mask == 0 else None)
        if missing == "text":
            text = "I love deep learning" * 1024
        primary = self._neighbors(index, "t2t" if missing == "image" else "i2i")
        image_ids, r_l_list, image_mask = primary
        text_ids, text_labels, text_mask = self._neighbors(index, "t2t") if missing is None else primary

        def load_rows(modality, ids, pooled=False):
            # padding 复用本次加载的数组，不重复读取同一文件。
            cache = {}
            for item in dict.fromkeys(ids):
                value = np.load(f"{self.bank}/{modality}/{item}.npy")
                cache[item] = value.mean(0, dtype=np.float32) if pooled else value
            return [cache[item] for item in ids]
        sample = {
            "image": image,
            "text": text,
            "label": self.label_list[index],
            "r_t_list": load_rows("text", text_ids),
            "r_i_list": load_rows("image", image_ids),
            "missing_mask": self.missing_mask_list[index],
            "r_l_list": r_l_list
        }
        if self.qanc:
            sample.update(image_neighbor_mask=image_mask, text_neighbor_mask=text_mask)
        if self.clean_targets:
            # 仅训练缺失行读取本样本的干净特征，与检索到的邻居特征分开。
            sample["clean_modality"] = missing
            if missing is not None:
                path = f"{self.bank}/{missing}/{self.id_list[index]}.npy"
                sample["clean_target"] = np.load(path, allow_pickle=False)
                if missing == "text":
                    sample["clean_text"] = self.text_list[index]
            else:
                sample["clean_target"] = None
        if self.cross_role:
            ids = image_ids
            sample["neighbor_texts"] = [self.bank_text[i] for i in ids]
            if missing is None:
                # 两条检索通道各自按 ID 补齐配对特征，不按排名跨通道配对。
                sample["paired_text"] = np.stack(load_rows("text", ids))
                if self.need_t2t_pairs:
                    tids = text_ids
                    if self.dual_labels:
                        sample["t2t_labels"] = text_labels
                    sample["t2t_texts"] = [self.bank_text[i] for i in tids]
                    sample["t2t_image_mean"] = np.stack(load_rows("image", tids, pooled=True))
        return sample
    def __len__(self):
        return len(self.text_list)
