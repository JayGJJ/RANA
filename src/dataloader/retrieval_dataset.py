import numpy as np
import torch.utils.data
import os
import pandas as pd
from PIL import Image

class RetrievalDataset(torch.utils.data.Dataset):
    bank_splits = ("train", "valid")

    def __init__(self, split, max_text_len,  missing_type, missing_rate, k, **kargs):
        super().__init__()
        root = os.path.join("dataset", self.dataset_name)
        columns = ["item_id", "text", "label", "i2i_id_list", "t2t_id_list", "i2i_label_list", "t2t_label_list"]
        dataframe = pd.read_pickle(os.path.join(root, f"{split}.pkl"))[columns]
        self.bank = f"dataset/memory_bank/{self.dataset_name}"
        if missing_type == "image" or missing_type == "text":
            missing_table = pd.read_pickle(f"dataset/missing_table/single/{self.dataset_name}/missing_table.pkl")
        elif missing_type == "both":
            missing_table = pd.read_pickle(f"dataset/missing_table/both/{self.dataset_name}/missing_table.pkl")
        self.k = k
        self.cross_role = kargs.get("cross_role", False)
        self.dual_labels = kargs.get("complete_label_source", "i2i") == "dual_fusion"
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

    def __getitem__(self, index):
        k = self.k
        text = self.text_list[index]
        image = Image.open(fr'dataset/{self.dataset_name}/image/{self.id_list[index]}.{self.image_extension}').convert("RGB")
        r_t_list = []
        r_i_list = []

        # 单模态表的 0 表示该模态缺失；both 表为 0 缺文本、1 缺图像、2 完整。
        mask = self.missing_mask_list[index]
        missing = ("text", "image", None)[mask] if self.missing_type == "both" else (
            self.missing_type if mask == 0 else None)
        if missing == "text":
            text = "I love deep learning" * 1024
        image_ids = self.t2t_list[index] if missing == "image" else self.i2i_list[index]
        text_ids = self.i2i_list[index] if missing == "text" else self.t2t_list[index]
        r_l_list = self.t2t_r_l_list_list[index] if missing == "image" else self.i2i_r_l_list_list[index]
        for i in image_ids[:k]:
            r_i_list.append(np.load(f"{self.bank}/image/{i}.npy"))
        for i in text_ids[:k]:
            r_t_list.append(np.load(f"{self.bank}/text/{i}.npy"))
        sample = {
            "image": image,
            "text": text,
            "label": self.label_list[index],
            "r_t_list": r_t_list,
            "r_i_list": r_i_list,
            "missing_mask": self.missing_mask_list[index],
            "r_l_list": r_l_list[:k]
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
        if self.cross_role:
            ids = image_ids[:k]
            sample["neighbor_texts"] = [self.bank_text[i] for i in ids]
            if missing is None:
                # 完整样本的标签取自 i2i；额外取同一 ID 的文本，不改变 SAIM 的 t2t 输入。
                sample["paired_text"] = np.stack([np.load(f"{self.bank}/text/{i}.npy")
                                                  for i in ids])
                if self.dual_labels:
                    tids = text_ids[:k]
                    sample["t2t_labels"] = self.t2t_r_l_list_list[index][:k]
                    sample["t2t_texts"] = [self.bank_text[i] for i in tids]
                    sample["t2t_image_mean"] = np.stack([
                        np.load(f"{self.bank}/image/{i}.npy").mean(0, dtype=np.float32)
                        for i in tids])
                    # 同 ID 跨路出现时，有效邻居数应合并它的两份权重。
                    all_ids = list(ids) + list(tids)
                    groups = {item: j for j, item in enumerate(dict.fromkeys(all_ids))}
                    sample["label_id_groups"] = [groups[item] for item in all_ids]
        return sample
    def __len__(self):
        return len(self.text_list)
