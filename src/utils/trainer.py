import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from colorama import Back, Fore, Style
from .core_tools import (
    get_optim, 
    make_saving_folder_and_logger, 
    print_init_msg,
    load_model,
    get_dataset,
    compute_loss,
    get_evaluator,
    Collator,
    EarlyStopping
)
import os
from omegaconf import DictConfig
import numpy as np
from omegaconf import DictConfig
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def clean_reconstruction_loss(predictions, targets, text_mask):
    # 各模态先按有效元素求 MSE，再按缺失行数加权，避免图像 token 多而支配损失。
    weighted = next(iter(predictions.values())).new_zeros(())
    count = 0
    for modality, pred in predictions.items():
        n = pred.shape[0]
        target = targets[modality]
        if not n and target is None:
            continue
        if target is None or target.shape != pred.shape:
            raise ValueError(f"Unaligned clean {modality} targets.")
        if modality == "text":
            if text_mask is None or text_mask.shape != pred.shape[:2]:
                raise ValueError("Unaligned clean text token mask.")
            pred, target = pred[text_mask], target[text_mask]
        weighted = weighted + n * torch.nn.functional.mse_loss(pred, target.detach())
        count += n
    return weighted / max(count, 1)


class NeighborStats:
    def __init__(self):
        self.totals = None
        self.selected = None

    def update(self, preds, inputs):
        if "image_neighbor_mask" in inputs:
            # 记录实际入选数（不是 1/Σw²）；缺失行的两种输入共享可见模态的检索结果。
            image, text = inputs["image_neighbor_mask"].sum(1), inputs["text_neighbor_mask"].sum(1)
            missing = preds["evidence_missing_mask"]
            counts = torch.stack(((image * missing).sum(), missing.sum(), (image * ~missing).sum(),
                                  (text * ~missing).sum(), (~missing).sum()))
            self.selected = counts if self.selected is None else self.selected + counts
        if "cls_effective_k" not in preds:
            return
        cls, rec = preds["cls_effective_k"], preds["rec_effective_k"]
        labels = inputs["r_l_list"]
        mixed = preds.get("cls_mixed_labels")
        if mixed is None:
            mixed = (labels != labels[:, :1]).flatten(1).any(dim=1)
        # 累加各组的和与计数，等整个 split 结束后再等权平均，避免受 batch 组成影响。
        missing = preds["evidence_missing_mask"]
        totals = []
        for mask in (missing, ~missing, missing & mixed, ~missing & mixed):
            totals.extend(((cls * mask).sum(dtype=torch.float64), mask.sum()))
        batch = torch.stack((*totals, rec.sum(dtype=torch.float64), rec.new_tensor(rec.numel())))
        if self.totals is None:
            self.totals = batch
        else:
            self.totals += batch

    def log(self, logger, split):
        if self.selected is not None:
            missing, nm, image, text, nc = self.selected.tolist()
            def mean(total, n):
                return f"{total/n:.3f}" if n else "N/A"
            logger.info(f"{split}: QANC selected_k_missing={mean(missing, nm)}, "
                        f"selected_k_complete_i2i={mean(image, nc)}, selected_k_complete_t2t={mean(text, nc)}")
        if self.totals is None:
            return
        values = self.totals.tolist()
        groups = list(zip(values[::2], values[1::2]))
        def field(key, *groups):
            means = [total / count for total, count in groups if count]
            mean = f"{sum(means) / len(means):.3f}" if means else "N/A"
            return f"{key}={mean} (n={int(sum(count for _, count in groups))})"

        missing, complete, mixed_missing, mixed_complete, rec = groups
        fields = [field("cls_effective_k", missing, complete),
                  field("cls_effective_k_missing", missing),
                  field("cls_effective_k_complete", complete),
                  field("cls_effective_k_mixed_labels", mixed_missing, mixed_complete),
                  field("rec_effective_k_missing", rec)]
        logger.info(f"{split}: " + ", ".join(fields))


class Trainer():
    def __init__(self,
                 cfg: DictConfig):
        self.cfg = cfg
        self.epochs = cfg.epochs
        self.dataset_name = cfg.data_para.dataset_name
        self.device = cfg.device
        self.task = cfg.data_para.dataset_name
        self.father_folder_name, self.folder_name, self.logger = make_saving_folder_and_logger(cfg)
        self.model = load_model(
            device = self.device, 
            **cfg.data_para,
            **cfg.model_para)
        self.model.to(self.device)
        self.clean_reconstruction = cfg.get("clean_reconstruction", False)
        train_dataset = get_dataset(split='train', clean_reconstruction=self.clean_reconstruction,
                                    **cfg.data_para, **cfg.model_para)
        test_dataset = get_dataset(split='test', **cfg.data_para, **cfg.model_para)
        collator = Collator(**cfg.data_para, **cfg.model_para)
        self.train_data_loader = DataLoader(dataset=train_dataset, batch_size=cfg.batch_size, collate_fn=collator, num_workers=cfg.num_workers, shuffle=True)
        self.test_data_loader = DataLoader(dataset=test_dataset, batch_size=cfg.batch_size, collate_fn=collator, num_workers=cfg.num_workers)
        if self.dataset_name != 'food101':
            valid_dataset = get_dataset(split='valid', **cfg.data_para, **cfg.model_para)
            self.valid_data_loader = DataLoader(dataset=valid_dataset, batch_size=cfg.batch_size, collate_fn=collator, num_workers=cfg.num_workers, shuffle=True)
        self.optimizer, self.scheduler = get_optim(max_steps=len(self.train_data_loader) * self.epochs, model=self.model, **cfg.optim_para)
        self.evaluator = get_evaluator(self.dataset_name, cfg.device)
        self.early_stopping = EarlyStopping(patience=cfg.patience, path=os.path.join(self.father_folder_name, self.folder_name, 'best_model.pth'))
    def run(self):
        print_init_msg(self.logger, self.cfg)
        for epoch in range(self.epochs):
            self.logger.info(f'Current Epoch: {epoch + 1}')
            self._train()
            if self.dataset_name != 'food101':
                self._valid(split='valid', use_early_stopping=True)
                self._valid('test')
            else:
                self._valid('test', use_early_stopping=True)
            if self.early_stopping.early_stop:
                self.logger.info(f"{Fore.GREEN}Early stopping at epoch {epoch}")
                break
        self.model.load_state_dict(torch.load(os.path.join(self.father_folder_name, self.folder_name, 'best_model.pth'), weights_only=False))
        best_metrics = self._valid(split='test', final_turn=True)
        if self.task == 'hatememes':
            self.logger.info(f"Final Tesing AUROC: {best_metrics['auroc']}")
        elif self.task == 'food101':
            self.logger.info(f"Final Tesing Accuracy: {best_metrics['accuracy']}")
        elif self.task == 'mmimdb':
            self.logger.info(f"Final Tesing F1_micro: {best_metrics['f1_micro']}")

    def _train(self):
        loss_list =  []
        neighbor_stats = NeighborStats()
        self.model.train()
        pbar = tqdm(self.train_data_loader, bar_format=f"{Fore.BLUE}{{l_bar}}{{bar}}{{r_bar}}", desc='Training')
        for batch in pbar:
            inputs = {key: val.to(self.device) if isinstance(val, torch.Tensor) else val for key, val in batch.items()}
            labels = inputs.pop('label')
            # 真值不进入分类前向，仅用于训练集缺失行的 MSE。
            if self.clean_reconstruction:
                targets = {m: inputs.pop(f"clean_{m}_target", None) for m in ("text", "image")}
                token_mask = inputs.pop("target_mask", None)
                inputs["return_missing_prediction"] = True
            preds = self.model(**inputs)
            neighbor_stats.update(preds, inputs)
            if self.clean_reconstruction:
                preds["recon_loss"] = clean_reconstruction_loss(
                    preds.pop("missing_prediction"), targets, token_mask)
                if not loss_list:
                    self.logger.info(f"Clean-target MSE (first batch): {preds['recon_loss'].item():.6f}")
            loss = compute_loss(labels, self.dataset_name, **preds)
            loss_list.append(loss.item())
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.scheduler.step()
        
        self.logger.info(f"{Fore.BLUE}Train: Loss: {np.mean(loss_list)}{Style.RESET_ALL}")
        neighbor_stats.log(self.logger, "train")

    def _valid(self, split, use_early_stopping=False, final_turn=False):
        self.model.eval()
        loss_list = []
        neighbor_stats = NeighborStats()

        if split == 'valid':
            f_color = Fore.YELLOW
            data_loader = self.valid_data_loader
            desc = 'Validating'
        elif split == 'test':
            f_color = Fore.RED
            data_loader = self.test_data_loader
            desc = 'Testing'
        else:
            raise ValueError(f"Invalid split: {split}")
        
        pbar = tqdm(data_loader, bar_format=f"{f_color}{{l_bar}}{{bar}}{{r_bar}}", desc=desc)

        with torch.no_grad():
            for batch in pbar:
                inputs = {key: val.to(self.device) if isinstance(val, torch.Tensor) else val for key, val in batch.items()}
                labels = inputs.pop('label')
                preds = self.model(**inputs)
                neighbor_stats.update(preds, inputs)
                loss = compute_loss(labels, self.dataset_name, **preds)
                loss_list.append(loss.item())
                self.evaluator.update(preds=preds['output'], labels=labels)

        metrics = self.evaluator.compute()
        neighbor_stats.log(self.logger, f"final {split}" if final_turn else split)
        if not final_turn:
            self.logger.info(f"{f_color}{split}: Loss: {np.mean(loss_list)}{Style.RESET_ALL}")
            if self.task == 'hatememes':
                self.logger.info(f"{f_color}{split}: AUROC: {metrics['auroc']}{Style.RESET_ALL}")
                score = metrics['auroc']
            elif self.task == 'food101':
                self.logger.info(f"{f_color}{split}: Accuracy: {metrics['accuracy']}{Style.RESET_ALL}")
                score = metrics['accuracy']
            elif self.task == 'mmimdb':
                self.logger.info(f"{f_color}{split}: F1_micro: {metrics['f1_micro']}{Style.RESET_ALL}")
                self.logger.info(f"{f_color}{split}: F1_sample: {metrics['f1_sample']}{Style.RESET_ALL}")
                score = metrics['f1_micro']
            else:
                raise ValueError(f"Invalid task: {self.task}")
            if use_early_stopping:
                self.early_stopping(score, self.model)
        else:
            return metrics
