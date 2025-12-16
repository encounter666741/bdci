"""基于验证集的 Stacking 集成推理脚本

这个脚本实现了两层 Stacking:
1. 第一层：训练好的深度模型（TGN/GraphSAGE/DyGFormer）
2. 第二层：Logistic Regression 元学习器，学习如何最优组合第一层的预测
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import NeighborLoader

from src.data.dataset import Phase1TemporalDataset
from src.models import GraphSAGEClassifier, TemporalGraphClassifier, DyGFormerClassifier
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _build_model(cfg, dataset, device):
    """构建模型（复用 predict.py 的逻辑）"""
    model_type = getattr(cfg.model, "type", "tgn")
    in_channels = dataset.node_features().size(1)
    
    if model_type == "graphsage":
        model = GraphSAGEClassifier(
            in_channels=in_channels,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        )
    elif model_type == "dygformer":
        model = DyGFormerClassifier(
            in_channels=in_channels,
            num_edge_types=dataset.num_edge_types,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            dropout=cfg.model.dropout,
            time_dim=cfg.model.time_dim,
            transformer_layers=getattr(cfg.model, "transformer_layers", 2),
        )
    else:  # tgn
        model = TemporalGraphClassifier(
            in_channels=in_channels,
            num_edge_types=dataset.num_edge_types,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            num_heads=cfg.model.num_heads,
            dropout=cfg.model.dropout,
            time_dim=cfg.model.time_dim,
        )
    
    return model.to(device), model_type


def _predict_on_nodes(
    model,
    dataset,
    node_idx: torch.Tensor,
    cfg,
    device,
    model_type: str,
) -> np.ndarray:
    """在指定节点上预测概率"""
    model.eval()
    
    # 使用较小的 batch_size 确保稳定性
    batch_size = min(16384, getattr(cfg.inference, "batch_size", 16384))
    if model_type == "dygformer":
        batch_size = min(2048, batch_size)  # DyGFormer 特殊处理
    
    loader = NeighborLoader(
        dataset.static_data(),
        input_nodes=node_idx,
        batch_size=batch_size,
        num_neighbors=list(cfg.training.num_neighbors),
        shuffle=False,
    )
    
    prob_dict = {}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            
            if model_type == "graphsage":
                logits = model(batch.x, batch.edge_index)
            else:
                logits = model(batch.x, batch.edge_index, batch.edge_attr)
            
            prob = torch.softmax(logits[: batch.batch_size], dim=-1)[:, 1]
            node_ids = batch.n_id[: batch.batch_size].cpu().numpy()
            prob_dict.update({int(nid): float(p) for nid, p in zip(node_ids, prob.cpu())})
    
    # 确保所有节点都有预测
    probs = np.array([prob_dict[int(idx)] for idx in node_idx.numpy()], dtype=np.float32)
    return probs


def collect_predictions(
    dataset: Phase1TemporalDataset,
    node_idx: torch.Tensor,
    models_config: List[Dict],
    device: torch.device,
) -> np.ndarray:
    """收集所有模型在指定节点上的预测
    
    Returns:
        np.ndarray: shape (N_nodes, N_models)，每列是一个模型的预测概率
    """
    predictions = []
    
    for i, model_cfg_entry in enumerate(models_config):
        config_path = model_cfg_entry["config"]
        checkpoint_path = Path(model_cfg_entry["checkpoint"])
        model_name = model_cfg_entry.get("name", f"model_{i}")
        
        if not checkpoint_path.exists():
            LOGGER.warning(f"跳过不存在的 checkpoint: {checkpoint_path}")
            continue
        
        LOGGER.info(f"加载模型 {model_name} (config={config_path}, checkpoint={checkpoint_path})")
        
        # 加载配置和模型
        cfg = load_config(config_path)
        model, model_type = _build_model(cfg, dataset, device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        
        # 预测
        preds = _predict_on_nodes(model, dataset, node_idx, cfg, device, model_type)
        predictions.append(preds)
        
        LOGGER.info(f"  {model_name} 预测完成，均值={preds.mean():.4f}")
        
        # 释放显存
        del model
        torch.cuda.empty_cache()
    
    return np.stack(predictions, axis=1)  # (N, M)


def train_meta_learner(
    X_val: np.ndarray,
    y_val: np.ndarray,
    meta_model_type: str = "logistic",
) -> object:
    """训练元学习器
    
    Args:
        X_val: shape (N_val, N_models)，验证集上各模型的预测
        y_val: shape (N_val,)，验证集标签
        meta_model_type: 元学习器类型，'logistic' 或 'lgb'
    
    Returns:
        训练好的元学习器
    """
    LOGGER.info(f"训练元学习器 ({meta_model_type})...")
    
    if meta_model_type == "logistic":
        meta_model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight='balanced',
            random_state=2025,
            solver='lbfgs',
        )
        meta_model.fit(X_val, y_val)
        
        # 输出权重
        weights = meta_model.coef_[0]
        LOGGER.info(f"  元学习器权重: {weights}")
        
    elif meta_model_type == "lgb":
        try:
            import lightgbm as lgb
            meta_model = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.05,
                num_leaves=31,
                max_depth=5,
                random_state=2025,
                class_weight='balanced',
                verbose=-1,
            )
            meta_model.fit(X_val, y_val)
        except ImportError:
            LOGGER.warning("lightgbm 未安装，回退到 Logistic Regression")
            return train_meta_learner(X_val, y_val, meta_model_type="logistic")
    else:
        raise ValueError(f"不支持的 meta_model_type: {meta_model_type}")
    
    return meta_model


def main(config_path: str, meta_model_type: str = "logistic"):
    """主函数"""
    setup_logging()
    
    # 加载主配置（用于获取数据路径和种子）
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info(f"使用设备: {device}")
    
    # 加载数据集
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    
    # 划分验证集（必须与训练时一致）
    train_idx, val_idx = dataset.train_val_split(
        val_ratio=getattr(cfg.data, "val_ratio", 0.1),
        seed=cfg.experiment.seed,
    )
    test_idx = dataset.raw.test_idx
    
    LOGGER.info(f"数据集大小 - 训练: {train_idx.size(0)}, 验证: {val_idx.size(0)}, 测试: {test_idx.size(0)}")
    
    # 配置要集成的模型
    models_config = [
        {
            "name": "TGN",
            "config": "configs/dgraph_phase1.yaml",
            "checkpoint": "models/checkpoints/dgraph_phase1_tgn_best.pt",
        },
        {
            "name": "GraphSAGE",
            "config": "configs/dgraph_phase1_graphsage.yaml",
            "checkpoint": "models/checkpoints/dgraph_phase1_graphsage_best.pt",
        },
        {
            "name": "DyGFormer",
            "config": "configs/dgraph_phase1_dygformer.yaml",
            "checkpoint": "models/checkpoints/dgraph_phase1_dygformer_best.pt",
        },
    ]
    
    # 1. 收集验证集预测
    LOGGER.info("=" * 60)
    LOGGER.info("阶段 1: 收集验证集预测")
    LOGGER.info("=" * 60)
    X_val = collect_predictions(dataset, val_idx, models_config, device)
    y_val = dataset.raw.y[val_idx].numpy()
    
    # 输出单模型在验证集上的 AUC
    LOGGER.info("\n单模型验证集 AUC:")
    for i, model_cfg in enumerate(models_config):
        try:
            auc_single = roc_auc_score(y_val, X_val[:, i])
            LOGGER.info(f"  {model_cfg['name']}: {auc_single:.6f}")
        except:
            pass
    
    # 2. 训练元学习器
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("阶段 2: 训练元学习器")
    LOGGER.info("=" * 60)
    meta_model = train_meta_learner(X_val, y_val, meta_model_type=meta_model_type)
    
    # 验证 Stacking 效果
    val_pred_meta = meta_model.predict_proba(X_val)[:, 1]
    val_auc_meta = roc_auc_score(y_val, val_pred_meta)
    LOGGER.info(f"\n⭐ Stacking 验证集 AUC: {val_auc_meta:.6f}")
    
    # 3. 收集测试集预测
    LOGGER.info("\n" + "=" * 60)
    LOGGER.info("阶段 3: 测试集预测")
    LOGGER.info("=" * 60)
    X_test = collect_predictions(dataset, test_idx, models_config, device)
    
    # 4. 元学习器集成
    test_pred_meta = meta_model.predict_proba(X_test)[:, 1]
    
    # 5. 保存结果
    submission = np.stack([1 - test_pred_meta, test_pred_meta], axis=1)
    output_path = Path("outputs/submissions/phase1_stacking.npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, submission.astype(np.float32))
    
    LOGGER.info(f"\n✅ Stacking 预测完成!")
    LOGGER.info(f"   输出: {output_path}")
    LOGGER.info(f"   形状: {submission.shape}")
    LOGGER.info(f"   均值: {test_pred_meta.mean():.4f}")
    LOGGER.info(f"   最小值: {test_pred_meta.min():.4f}")
    LOGGER.info(f"   最大值: {test_pred_meta.max():.4f}")
    
    # 6. 对比简单加权平均
    simple_avg = X_test.mean(axis=1)
    submission_avg = np.stack([1 - simple_avg, simple_avg], axis=1)
    output_avg_path = Path("outputs/submissions/phase1_simple_ensemble.npy")
    np.save(output_avg_path, submission_avg.astype(np.float32))
    LOGGER.info(f"\n   对比: 简单平均输出到 {output_avg_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stacking 集成推理")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgraph_phase1.yaml",
        help="主配置文件路径（用于获取数据集配置）",
    )
    parser.add_argument(
        "--meta-model",
        type=str,
        default="logistic",
        choices=["logistic", "lgb"],
        help="元学习器类型",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.config, args.meta_model)

