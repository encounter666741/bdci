"""Phase1 数据集的训练脚本。"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Tuple
import argparse

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import NeighborLoader

from src.data.dataset import Phase1TemporalDataset
from src.models import GraphSAGEClassifier, TemporalGraphClassifier, DyGFormerClassifier
from src.utils.config import Config, load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


class FocalLoss(nn.Module):
    """二分类多类通用的 Focal Loss 实现。"""

    def __init__(self, alpha: Tensor | None, gamma: float = 2.0) -> None:
        super().__init__()
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None
        self.gamma = gamma

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        log_prob = F.log_softmax(logits, dim=-1)
        prob = log_prob.exp()
        target_prob = prob.gather(1, target.unsqueeze(1)).squeeze(1)
        focal_weight = (1 - target_prob).pow(self.gamma)
        loss = -focal_weight * log_prob.gather(1, target.unsqueeze(1)).squeeze(1)
        if self.alpha is not None:
            alpha_weight = self.alpha[target]
            loss = loss * alpha_weight
        return loss.mean()


def _build_val_loader(
    dataset: Phase1TemporalDataset,
    val_idx: Tensor,
    batch_size: int,
    num_neighbors: Tuple[int, ...],
) -> NeighborLoader:
    data = dataset.static_data()
    return NeighborLoader(
        data,
        input_nodes=val_idx,
        batch_size=batch_size,
        num_neighbors=list(num_neighbors),
        shuffle=False,
    )


def _sampling_probs(
    dataset: Phase1TemporalDataset,
    train_idx: Tensor,
    sampler_cfg,
    epoch: int,
) -> Tensor:
    labels = dataset.raw.y[train_idx]
    probs = torch.ones(train_idx.size(0), dtype=torch.float32)

    if getattr(sampler_cfg, "enable", False):
        pos_multiplier = getattr(sampler_cfg, "positive_multiplier", 1.0)
        anneal_gamma = getattr(sampler_cfg, "anneal_gamma", 1.0)
        if anneal_gamma != 1.0:
            pos_multiplier *= anneal_gamma ** max(epoch - 1, 0)

        pos_mask = labels == 1
        if pos_mask.any():
            probs[pos_mask] *= pos_multiplier

        recency_weight = getattr(sampler_cfg, "recency_weight", 0.0)
        if recency_weight != 0.0:
            recency = dataset.node_recency()[train_idx]
            probs *= torch.exp(recency * recency_weight)

    min_prob = getattr(sampler_cfg, "min_prob", 1e-6)
    probs += min_prob
    probs = probs / probs.sum()
    return probs


def _build_train_loader(
    dataset: Phase1TemporalDataset,
    train_idx: Tensor,
    probs: Tensor,
    batch_size: int,
    num_neighbors: Tuple[int, ...],
) -> NeighborLoader:
    data = dataset.static_data()
    sampled_idx = train_idx[torch.multinomial(probs, train_idx.size(0), replacement=True)]
    return NeighborLoader(
        data,
        input_nodes=sampled_idx,
        batch_size=batch_size,
        num_neighbors=list(num_neighbors),
        shuffle=False,
        replace=True,
    )


def _class_weights(labels: Tensor) -> Tensor:
    pos = (labels == 1).sum().item()
    neg = (labels == 0).sum().item()
    if pos == 0:
        raise ValueError("训练标签中未包含正样本，无法计算类别权重")
    weight_pos = neg / pos
    return torch.tensor([1.0, weight_pos], dtype=torch.float32)


def _build_loss_fn(class_weights: Tensor, loss_cfg, device: torch.device) -> nn.Module:
    if loss_cfg is not None and getattr(loss_cfg, "type", "cross_entropy") == "focal":
        alpha = class_weights / class_weights.sum()
        return FocalLoss(alpha=alpha.to(device), gamma=getattr(loss_cfg, "gamma", 2.0))
    return nn.CrossEntropyLoss(weight=class_weights.to(device))


def _model_forward(model: nn.Module, batch, model_type: str) -> Tensor:
    if model_type == "graphsage":
        return model(batch.x, batch.edge_index)
    return model(batch.x, batch.edge_index, batch.edge_attr)


def _train_one_epoch(
    model: nn.Module,
    loader: NeighborLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip: float,
    model_type: str,
    criterion: nn.Module,
    gradient_accumulation_steps: int = 1,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_nodes = 0
    correct = 0

    for step, batch in enumerate(loader, start=1):
        batch = batch.to(device)
        
        logits = _model_forward(model, batch, model_type)
        target = batch.y[: batch.batch_size]
        loss = criterion(logits[: batch.batch_size], target)
        
        # 梯度累积
        loss = loss / gradient_accumulation_steps
        loss.backward()
        
        if step % gradient_accumulation_steps == 0:
            if gradient_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * batch.batch_size * gradient_accumulation_steps
        total_nodes += batch.batch_size
        preds = logits[: batch.batch_size].argmax(dim=-1)
        correct += (preds == target).sum().item()

    # 处理最后不足 gradient_accumulation_steps 的批次
    if step % gradient_accumulation_steps != 0:
        if gradient_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
        optimizer.step()
        optimizer.zero_grad()

    avg_loss = total_loss / max(total_nodes, 1)
    acc = correct / max(total_nodes, 1)
    return avg_loss, acc


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    loader: NeighborLoader,
    device: torch.device,
    model_type: str,
    class_weights: Tensor | None = None,
) -> Tuple[float, float]:
    model.eval()
    losses = []
    preds_list = []
    labels_list = []
    if class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    for batch in loader:
        batch = batch.to(device)
        logits = _model_forward(model, batch, model_type)
        target = batch.y[: batch.batch_size]

        # 检查 logits 是否包含 NaN/Inf
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            LOGGER.warning("检测到 logits 包含 NaN 或 Inf，跳过该批次")
            continue

        loss = criterion(logits[: batch.batch_size], target)
        
        # 检查 loss 是否为 NaN
        if torch.isnan(loss) or torch.isinf(loss):
            LOGGER.warning("检测到 loss 为 NaN 或 Inf，跳过该批次")
            continue
            
        losses.append(loss.item())

        prob = torch.softmax(logits[: batch.batch_size], dim=-1)[:, 1]
        
        # 检查概率是否有效
        if torch.isnan(prob).any() or torch.isinf(prob).any():
            LOGGER.warning("检测到 prob 包含 NaN 或 Inf，跳过该批次")
            continue
            
        preds_list.append(prob.cpu())
        labels_list.append(target.cpu())

    if not preds_list or len(preds_list) == 0:
        LOGGER.warning("验证集所有批次均无效，返回 NaN")
        return float("nan"), float("nan")

    y_pred = torch.cat(preds_list).numpy()
    y_true = torch.cat(labels_list).numpy()
    
    # 确保标签中至少有两个类别
    if len(np.unique(y_true)) < 2:
        LOGGER.warning("验证集标签只有一个类别，无法计算 AUC")
        return float(np.mean(losses)) if losses else float("nan"), float("nan")
    
    try:
        auc = roc_auc_score(y_true, y_pred)
    except ValueError as e:
        LOGGER.warning(f"计算 AUC 失败: {e}")
        auc = float("nan")

    avg_loss = float(np.mean(losses)) if losses else float("nan")
    return avg_loss, auc


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    setup_logging()

    random.seed(cfg.experiment.seed)
    np.random.seed(cfg.experiment.seed)
    torch.manual_seed(cfg.experiment.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.experiment.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("使用设备: %s", device)

    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    train_idx_all, val_idx = dataset.train_val_split(
        val_ratio=cfg.data.val_ratio,
        seed=cfg.experiment.seed,
    )

    val_loader = _build_val_loader(
        dataset,
        val_idx,
        batch_size=cfg.training.batch_size,
        num_neighbors=tuple(cfg.training.num_neighbors),
    )

    model_type = getattr(cfg.model, "type", "tgn")
    if model_type == "graphsage":
        model = GraphSAGEClassifier(
            in_channels=dataset.node_features().size(1),
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        ).to(device)
    elif model_type == "dygformer":
        model = DyGFormerClassifier(
            in_channels=dataset.node_features().size(1),
            num_edge_types=dataset.num_edge_types,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            dropout=cfg.model.dropout,
            time_dim=cfg.model.time_dim,
            transformer_layers=getattr(cfg.model, "transformer_layers", 2),
        ).to(device)
        pretrained_path = getattr(cfg.model, "pretrained_encoder_path", None)
        if pretrained_path:
            path = Path(pretrained_path)
            if path.exists():
                state_dict = torch.load(path, map_location=device)
                model.encoder.load_state_dict(state_dict, strict=False)
                LOGGER.info("已加载预训练编码器权重: %s", path)
            else:
                LOGGER.warning("未找到预训练编码器权重: %s", path)
    else:
        model = TemporalGraphClassifier(
            in_channels=dataset.node_features().size(1),
            num_edge_types=dataset.num_edge_types,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            dropout=cfg.model.dropout,
            time_dim=cfg.model.time_dim,
        ).to(device)

        pretrained_path = getattr(cfg.model, "pretrained_encoder_path", None)
        if pretrained_path:
            path = Path(pretrained_path)
            if path.exists():
                state_dict = torch.load(path, map_location=device)
                model.encoder.load_state_dict(state_dict, strict=False)
                LOGGER.info("已加载预训练编码器权重: %s", path)
            else:
                LOGGER.warning("未找到预训练编码器权重: %s", path)

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
    )

    lr_scheduler = None
    lr_scheduler_type = getattr(cfg.training, "lr_scheduler", None)
    if lr_scheduler_type == "cosine":
        lr_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=cfg.training.epochs - cfg.training.warmup_epochs,
            eta_min=cfg.training.lr * 0.01,
        )

    class_weights = _class_weights(dataset.raw.y[train_idx_all])

    best_auc = 0.0
    best_state = None
    patience = getattr(cfg.training, "patience", 0)
    patience_counter = 0

    sampler_cfg_raw = getattr(cfg.training, "sampler", None)
    if isinstance(sampler_cfg_raw, Config):
        sampler_cfg = sampler_cfg_raw
    elif sampler_cfg_raw is None:
        sampler_cfg = Config({})
    else:
        sampler_cfg = Config(sampler_cfg_raw)
    freeze_epochs = getattr(cfg.model, "freeze_encoder_epochs", 0)

    loss_cfg = getattr(cfg.training, "loss", None)
    criterion = _build_loss_fn(class_weights, loss_cfg, device)

    for epoch in range(1, cfg.training.epochs + 1):
        if hasattr(model, "encoder"):
            for param in model.encoder.parameters():
                param.requires_grad = epoch > freeze_epochs

        probs = _sampling_probs(dataset, train_idx_all, sampler_cfg, epoch)
        train_loader = _build_train_loader(
            dataset,
            train_idx_all,
            probs,
            batch_size=cfg.training.batch_size,
            num_neighbors=tuple(cfg.training.num_neighbors),
        )

        gradient_accumulation_steps = getattr(cfg.training, "gradient_accumulation_steps", 1)
        train_loss, train_acc = _train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            cfg.training.gradient_clip,
            model_type,
            criterion,
            gradient_accumulation_steps,
        )

        val_loss, val_auc = _evaluate(
            model,
            val_loader,
            device,
            model_type,
            class_weights,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        LOGGER.info(
            "epoch=%d lr=%.6f train_loss=%.4f train_acc=%.4f val_loss=%.4f val_auc=%.4f",
            epoch,
            current_lr,
            train_loss,
            train_acc,
            val_loss,
            val_auc,
        )

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1

        if lr_scheduler is not None and epoch >= cfg.training.warmup_epochs:
            lr_scheduler.step()

        if patience > 0 and patience_counter >= patience:
            LOGGER.info("早停触发，当前 epoch=%d，最佳 AUC=%.4f", epoch, best_auc)
            break

    if best_state is not None:
        ckpt_path = Path("models/checkpoints") / f"{cfg.experiment.name}_best.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_path)
        LOGGER.info("已保存最佳模型到 %s (AUC=%.4f)", ckpt_path, best_auc)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="监督训练脚本")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgraph_phase1.yaml",
        help="配置文件路径",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.config)

