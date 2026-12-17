import numpy as np
import torch.utils.data
import os
import pandas as pd
from PIL import Image
from canc import CANC


class RetrievalDataset(torch.utils.data.Dataset):
    bank_splits = ("train", "valid")

    def __init__(self, split, max_text_len, missing_type, missing_rate, k, canc=False, **kargs):
        super().__init__()
        root = os.path.join("dataset", self.dataset_name)
        columns = ["item_id", "text", "label", "i2i_id_list", "t2t_id_list", "i2i_label_list", "t2t_label_list"]
        selector = CANC(k) if canc else None
        if canc:
            columns += ["q_i", "q_t"]
        dataframe = pd.read_pickle(os.path.join(root, f"{split}.pkl"))
        if canc and not {"q_i", "q_t"}.issubset(dataframe.columns):
            raise ValueError(f"CANC requires CLIP vectors q_i and q_t in {root}/{split}.pkl")
        dataframe = dataframe[columns]
        self.bank = f"dataset/memory_bank/{self.dataset_name}"
        if missing_type == "image" or missing_type == "text":
            missing_table = pd.read_pickle(f"dataset/missing_table/single/{self.dataset_name}/missing_table.pkl")
        elif missing_type == "both":
            missing_table = pd.read_pickle(f"dataset/missing_table/both/{self.dataset_name}/missing_table.pkl")
        self.k = k
        self.use_rdnw = kargs.get("rdnw", False)
        self.dual_labels = kargs.get("complete_label_source", "i2i") == "dual_fusion"
        if self.use_rdnw or canc:
            self.bank_text = {}
            bank_columns = ["item_id", "text"] + (["q_i", "q_t"] if canc else [])
            for part in self.bank_splits:
                bank = dataframe if part == split else pd.read_pickle(os.path.join(root, f"{part}.pkl"))[bank_columns]
                if self.use_rdnw:
                    self.bank_text.update(zip(bank.item_id, bank.text))
                if canc:
                    selector.add_bank(bank)
                del bank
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
        if canc:
            # 每个 split 仅重排一次，DataLoader 不保留 CLIP 索引，也不在每轮重复计算。
            images, texts = dataframe.q_i.to_numpy(), dataframe.q_t.to_numpy()
            for i, item in enumerate(self.id_list):
                missing = self._missing(i)
                if missing != "image":  # 图像可见：融合 i2i 与 i2t 名次
                    self.i2i_list[i], self.i2i_r_l_list_list[i] = selector.select(
                        item, images[i], self.i2i_list[i], self.i2i_r_l_list_list[i], "q_t")
                if missing != "text":  # 文本可见：融合 t2t 与 t2i 名次；完整样本独立执行两路
                    self.t2t_list[i], self.t2t_r_l_list_list[i] = selector.select(
                        item, texts[i], self.t2t_list[i], self.t2t_r_l_list_list[i], "q_i")

    def _missing(self, index):
        # 单模态表的 0 表示该模态缺失；both 表为 0 缺文本、1 缺图像、2 完整。
        mask = self.missing_mask_list[index]
        if self.missing_type == "both":
            return ("text", "image", None)[mask]
        return self.missing_type if mask == 0 else None

    def _neighbors(self, index, channel):
        ids, labels = ((self.i2i_list, self.i2i_r_l_list_list) if channel == "i2i"
                       else (self.t2t_list, self.t2t_r_l_list_list))
        return ids[index][:self.k], labels[index][:self.k]

    def __getitem__(self, index):
        missing = self._missing(index)
        text = self.text_list[index]
        if self.use_rdnw and missing == "image":
            # RDNW 各提示器统一使用占位图，原图仅作为训练时的 clean_target。
            image = Image.new("RGB", (384, 384))
        else:
            image = Image.open(fr'dataset/{self.dataset_name}/image/{self.id_list[index]}.{self.image_extension}').convert("RGB")
        if missing == "text":
            text = "I love deep learning" * 1024
        primary = self._neighbors(index, "t2t" if missing == "image" else "i2i")
        image_ids, r_l_list = primary
        # i2i 单路对照中两种提示都使用图像邻域，不能把 i2i 标签配给 t2t 特征。
        use_t2t = missing is None and (not self.use_rdnw or self.dual_labels)
        text_ids, text_labels = self._neighbors(index, "t2t") if use_t2t else primary

        def load_rows(modality, ids, pooled=False):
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
        if self.use_rdnw:
            ids = image_ids
            sample["neighbor_texts"] = [self.bank_text[i] for i in ids]
            if missing is None:
                # 两条检索通道各自按 ID 补齐配对特征，不按排名跨通道配对。
                sample["paired_text"] = np.stack(load_rows("text", ids) if self.dual_labels else sample["r_t_list"])
                if self.dual_labels:
                    sample["t2t_labels"] = text_labels
                    sample["t2t_texts"] = [self.bank_text[i] for i in text_ids]
                    sample["t2t_image_mean"] = np.stack(load_rows("image", text_ids, pooled=True))
        return sample
    def __len__(self):
        return len(self.text_list)
