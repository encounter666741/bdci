"""高级 Stacking 集成（支持深度模型+树模型）

支持混合集成：
- 深度模型（TGN/GraphSAGE/DyGFormer）
- 树模型（LightGBM/XGBoost）
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List, Dict

import joblib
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


def _build_deep_model(cfg, dataset, device):
    """构建深度模型"""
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
    else:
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


def _predict_deep_model(model, dataset, node_idx, cfg, device, model_type):
    """深度模型预测"""
    model.eval()
    
    batch_size = min(16384, getattr(cfg.inference, "batch_size", 16384))
    if model_type == "dygformer":
        batch_size = min(2048, batch_size)
    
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
    
    probs = np.array([prob_dict[int(idx)] for idx in node_idx.numpy()], dtype=np.float32)
    return probs


def _predict_tree_model(model, dataset, node_idx):
    """树模型预测"""
    X = dataset.node_features().numpy()
    X_subset = X[node_idx.numpy()]
    
    if hasattr(model, 'predict'):  # LightGBM/XGBoost
        preds = model.predict(X_subset, num_iteration=getattr(model, 'best_iteration', None))
    else:
        raise ValueError(f"不支持的树模型类型: {type(model)}")
    
    return preds.astype(np.float32)


def collect_all_predictions(
    dataset: Phase1TemporalDataset,
    node_idx: torch.Tensor,
    models_config: List[Dict],
    device: torch.device,
) -> np.ndarray:
    """收集所有模型（深度+树）的预测"""
    predictions = []
    
    for model_cfg_entry in models_config:
        name = model_cfg_entry.get("name", "Unknown")
        model_type_tag = model_cfg_entry.get("type", "deep")  # 'deep' or 'tree'
        checkpoint_path = Path(model_cfg_entry["checkpoint"])
        
        if not checkpoint_path.exists():
            LOGGER.warning(f"跳过不存在的checkpoint: {checkpoint_path}")
            continue
        
        LOGGER.info(f"加载模型: {name} ({model_type_tag})")
        
        if model_type_tag == "tree":
            # 树模型
            model = joblib.load(checkpoint_path)
            preds = _predict_tree_model(model, dataset, node_idx)
        else:
            # 深度模型
            cfg = load_config(model_cfg_entry["config"])
            model, model_type = _build_deep_model(cfg, dataset, device)
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            preds = _predict_deep_model(model, dataset, node_idx, cfg, device, model_type)
            del model
            torch.cuda.empty_cache()
        
        predictions.append(preds)
        LOGGER.info(f"  {name} 预测完成，均值={preds.mean():.4f}, std={preds.std():.4f}")
    
    return np.stack(predictions, axis=1)


def train_meta_learner(X_val, y_val, meta_type="lgb"):
    """训练元学习器"""
    LOGGER.info(f"训练元学习器: {meta_type}")
    
    if meta_type == "logistic":
        meta = LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight='balanced',
            random_state=2025,
        )
        meta.fit(X_val, y_val)
        LOGGER.info(f"  Logistic 权重: {meta.coef_[0]}")
    elif meta_type == "lgb":
        import lightgbm as lgb
        pos_weight = (y_val == 0).sum() / max((y_val == 1).sum(), 1)
        meta = lgb.LGBMClassifier(
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=15,  # 小树，防止过拟合
            max_depth=4,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            scale_pos_weight=min(pos_weight, 10),
            random_state=2025,
            verbose=-1,
        )
        meta.fit(X_val, y_val)
        LOGGER.info(f"  LightGBM 元学习器训练完成，特征数={X_val.shape[1]}")
    else:
        raise ValueError(f"不支持的meta_type: {meta_type}")
    
    return meta


def main(config_path: str, meta_model: str = "lgb", include_tree: bool = True):
    """主函数"""
    setup_logging()
    cfg = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    LOGGER.info("=" * 80)
    LOGGER.info("Stacking v2：深度模型 + 树模型集成")
    LOGGER.info("=" * 80)
    
    # 加载数据
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    
    train_idx, val_idx = dataset.train_val_split(
        val_ratio=getattr(cfg.data, "val_ratio", 0.1),
        seed=cfg.experiment.seed,
    )
    test_idx = dataset.raw.test_idx
    
    LOGGER.info(f"数据集 - 训练: {train_idx.size(0)}, 验证: {val_idx.size(0)}, 测试: {test_idx.size(0)}")
    LOGGER.info(f"节点特征维度: {dataset.node_features().shape[1]}")
    
    # 配置模型
    models_config = [
        {"name": "TGN", "config": "configs/dgraph_phase1.yaml", 
         "checkpoint": "models/checkpoints/dgraph_phase1_tgn_best.pt", "type": "deep"},
        {"name": "GraphSAGE", "config": "configs/dgraph_phase1_graphsage.yaml", 
         "checkpoint": "models/checkpoints/dgraph_phase1_graphsage_best.pt", "type": "deep"},
        {"name": "DyGFormer", "config": "configs/dgraph_phase1_dygformer.yaml", 
         "checkpoint": "models/checkpoints/dgraph_phase1_dygformer_best.pt", "type": "deep"},
    ]
    
    if include_tree:
        lgb_path = Path("models/checkpoints/lightgbm_best.pkl")
        if lgb_path.exists():
            models_config.append(
                {"name": "LightGBM", "config": "configs/dgraph_phase1.yaml",
                 "checkpoint": str(lgb_path), "type": "tree"}
            )
    
    LOGGER.info(f"\n总计 {len(models_config)} 个模型参与集成")
    
    # 验证集预测
    LOGGER.info("\n阶段1: 收集验证集预测...")
    X_val = collect_all_predictions(dataset, val_idx, models_config, device)
    y_val = dataset.raw.y[val_idx].numpy()
    
    # 单模型 AUC
    LOGGER.info("\n单模型验证集 AUC:")
    for i, mcfg in enumerate(models_config):
        auc = roc_auc_score(y_val, X_val[:, i])
        LOGGER.info(f"  {mcfg['name']:15s} {auc:.6f}")
    
    # 训练元学习器
    LOGGER.info("\n阶段2: 训练元学习器...")
    meta = train_meta_learner(X_val, y_val, meta_type=meta_model)
    
    val_pred_meta = meta.predict_proba(X_val)[:, 1]
    val_auc_meta = roc_auc_score(y_val, val_pred_meta)
    LOGGER.info(f"\n⭐ Stacking 验证集 AUC: {val_auc_meta:.6f}")
    
    # 测试集预测
    LOGGER.info("\n阶段3: 测试集预测...")
    X_test = collect_all_predictions(dataset, test_idx, models_config, device)
    test_pred_meta = meta.predict_proba(X_test)[:, 1]
    
    # 保存
    submission = np.stack([1 - test_pred_meta, test_pred_meta], axis=1)
    output_path = Path("outputs/submissions/phase1_stacking_v2.npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, submission.astype(np.float32))
    
    LOGGER.info(f"\n✅ Stacking v2 完成!")
    LOGGER.info(f"   输出: {output_path}")
    LOGGER.info(f"   形状: {submission.shape}")
    LOGGER.info(f"   正类概率统计: mean={test_pred_meta.mean():.4f}, std={test_pred_meta.std():.4f}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stacking v2 集成")
    parser.add_argument("--config", type=str, default="configs/dgraph_phase1.yaml")
    parser.add_argument("--meta-model", type=str, default="lgb", choices=["logistic", "lgb"])
    parser.add_argument("--no-tree", action="store_true", help="不包含树模型")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    main(args.config, args.meta_model, include_tree=not args.no_tree)

