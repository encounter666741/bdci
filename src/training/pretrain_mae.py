"""针对 Phase1 数据的图掩码自监督预训练脚本。"""

from __future__ import annotations

import logging
import math
import random
from contextlib import nullcontext
from pathlib import Path
import argparse

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch_geometric.loader import NeighborLoader

from src.data.dataset import Phase1TemporalDataset
from src.models.temporal_gnn import TemporalGraphEncoder, TemporalGraphMAE
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _mask_nodes(
    target_nodes: int,
    total_nodes: int,
    mask_rate: float,
    device: torch.device,
) -> torch.Tensor:
    """仅在子图前 `target_nodes` 个中心节点上生成掩码。"""

    k = max(1, math.floor(target_nodes * mask_rate))
    perm = torch.randperm(target_nodes, device=device)[:k]
    mask = torch.zeros(total_nodes, dtype=torch.bool, device=device)
    mask[perm] = True
    return mask


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    pre_cfg = cfg.pretrain

    if not pre_cfg.enable:
        raise RuntimeError("配置中未启用预训练 (pretrain.enable=false)")

    setup_logging()

    random.seed(cfg.experiment.seed)
    np.random.seed(cfg.experiment.seed)
    torch.manual_seed(cfg.experiment.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.experiment.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("自监督预训练使用设备: %s", device)

    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    data = dataset.static_data()

    loader = NeighborLoader(
        data,
        input_nodes=dataset.raw.train_idx,
        batch_size=pre_cfg.batch_size,
        num_neighbors=list(pre_cfg.num_neighbors),
        shuffle=True,
        replace=True,
    )

    encoder = TemporalGraphEncoder(
        in_channels=dataset.node_features().size(1),
        num_edge_types=dataset.num_edge_types,
        hidden_dim=cfg.model.hidden_dim,
        num_layers=cfg.model.num_layers,
        num_heads=cfg.model.num_heads,
        dropout=cfg.model.dropout,
        time_dim=cfg.model.time_dim,
    )
    model = TemporalGraphMAE(encoder, num_edge_types=dataset.num_edge_types).to(device)

    optimizer = AdamW(model.parameters(), lr=pre_cfg.lr, weight_decay=pre_cfg.weight_decay)
    edge_loss_weight = getattr(pre_cfg, "edge_loss_weight", 0.3)
    temporal_contrast_weight = getattr(pre_cfg, "temporal_contrast_weight", 0.0)
    use_amp = device.type == "cuda" and getattr(pre_cfg, "amp", True)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_loss = float("inf")
    best_state = None

    for epoch in range(1, pre_cfg.epochs + 1):
        model.train()
        losses = []
        node_losses = []
        edge_losses = []
        contrast_losses = []

        for batch in loader:
            batch = batch.to(device)
            mask = _mask_nodes(
                target_nodes=batch.batch_size,
                total_nodes=batch.x.size(0),
                mask_rate=pre_cfg.mask_rate,
                device=device,
            )
            context = torch.cuda.amp.autocast if use_amp else nullcontext
            with context():
                pred, target, edge_logits, edge_labels = model(
                    batch.x,
                    batch.edge_index,
                    batch.edge_attr,
                    mask,
                )

                node_loss = F.mse_loss(pred, target)
                edge_loss = F.cross_entropy(edge_logits, edge_labels)
                loss = node_loss + edge_loss_weight * edge_loss

                if temporal_contrast_weight > 0.0:
                    h = model.encoder(batch.x, batch.edge_index, batch.edge_attr)
                    contrast_loss = _temporal_contrast_loss(h, batch, device)
                    loss = loss + temporal_contrast_weight * contrast_loss
                else:
                    contrast_loss = None

            optimizer.zero_grad()
            if use_amp:
                scaler.scale(loss).backward()
                if pre_cfg.gradient_clip > 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), pre_cfg.gradient_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), pre_cfg.gradient_clip)
                optimizer.step()

            losses.append(loss.item())
            node_losses.append(node_loss.item())
            edge_losses.append(edge_loss.item())
            if contrast_loss is not None:
                contrast_losses.append(contrast_loss.item())

        avg_loss = float(np.mean(losses))
        avg_node_loss = float(np.mean(node_losses))
        avg_edge_loss = float(np.mean(edge_losses))
        log_msg = f"pretrain epoch={epoch} loss={avg_loss:.6f} node_loss={avg_node_loss:.6f} edge_loss={avg_edge_loss:.6f}"
        if contrast_losses:
            log_msg += f" contrast_loss={np.mean(contrast_losses):.6f}"
        LOGGER.info(log_msg)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = model.encoder.state_dict()

    if best_state is None:
        raise RuntimeError("预训练未能成功收敛")

    ckpt_path = Path(pre_cfg.output_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    LOGGER.info("已保存编码器预训练权重到 %s (loss=%.6f)", ckpt_path, best_loss)


def _temporal_contrast_loss(h: torch.Tensor, batch, device: torch.device) -> torch.Tensor:
    """简单的时间对比损失：对同一批次内同一节点的不同邻居视角做对比。"""
    # 简化版：在当前批次内随机选取一些节点对，视为正样本对
    # 更完善的实现应在不同时间窗口对同节点做对比，此处作为占位
    if h.size(0) < 4:
        return torch.tensor(0.0, device=device)
    
    batch_size = min(batch.batch_size, h.size(0) // 2)
    anchor = h[:batch_size]
    positive = h[batch_size:2*batch_size]
    
    sim_pos = F.cosine_similarity(anchor, positive, dim=-1)
    
    # 简单负样本：随机打乱
    perm = torch.randperm(batch_size, device=device)
    negative = positive[perm]
    sim_neg = F.cosine_similarity(anchor, negative, dim=-1)
    
    # InfoNCE-like loss (temperature=0.1)
    temperature = 0.1
    logits = torch.cat([sim_pos.unsqueeze(1), sim_neg.unsqueeze(1)], dim=1) / temperature
    labels = torch.zeros(batch_size, dtype=torch.long, device=device)
    loss = F.cross_entropy(logits, labels)
    return loss

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GraphMAE 预训练脚本")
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

