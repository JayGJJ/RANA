import numpy as np
import torch.utils.data
import os
import pandas as pd
from PIL import Image

class HatememesDataset(torch.utils.data.Dataset):
    def __init__(self, split, max_text_len,  missing_type, missing_rate, k, **kargs):
        super().__init__()
        dataframe = pd.read_pickle(os.path.join('dataset/hatememes', f'{split}.pkl'))
        if missing_type == "image" or missing_type == "text":
            missing_table = pd.read_pickle('dataset/missing_table/single/hatememes/missing_table.pkl')
        elif missing_type == "both":
            missing_table = pd.read_pickle('dataset/missing_table/both/hatememes/missing_table.pkl')
        dataframe = pd.merge(dataframe, missing_table, on='item_id')
        self.k = k
        self.cross_role = kargs.get("cross_role", False)
        if self.cross_role:
            bank = pd.concat([pd.read_pickle(f"dataset/hatememes/{part}.pkl")[["item_id", "text"]]
                              for part in ("train", "valid")])
            self.bank_text = dict(zip(bank.item_id, bank.text))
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
        image = Image.open(fr'dataset/hatememes/image/{self.id_list[index]}.png').convert("RGB")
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
            r_i_list.append(np.load(f"dataset/memory_bank/hatememes/image/{i}.npy").tolist())
        for i in text_ids[:k]:
            r_t_list.append(np.load(f"dataset/memory_bank/hatememes/text/{i}.npy").tolist())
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
                path = f"dataset/memory_bank/hatememes/{missing}/{self.id_list[index]}.npy"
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
                sample["paired_text"] = np.stack([np.load(f"dataset/memory_bank/hatememes/text/{i}.npy")
                                                  for i in ids])
        return sample
    def __len__(self):
        return len(self.text_list)
