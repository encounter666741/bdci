"""LightGBM 模型训练脚本

基于增强特征训练树模型，与深度模型形成互补。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

from src.data.dataset import Phase1TemporalDataset
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def main(config_path: str = "configs/dgraph_phase1.yaml"):
    """主函数"""
    setup_logging()
    cfg = load_config(config_path)
    
    LOGGER.info("=" * 70)
    LOGGER.info("LightGBM 训练开始")
    LOGGER.info("=" * 70)
    
    # 加载数据（含增强特征）
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    
    # 提取特征
    X = dataset.node_features().numpy()
    y = dataset.raw.y.numpy()
    
    train_idx, val_idx = dataset.train_val_split(
        val_ratio=getattr(cfg.data, "val_ratio", 0.1),
        seed=cfg.experiment.seed,
    )
    
    X_train = X[train_idx.numpy()]
    y_train = y[train_idx.numpy()]
    X_val = X[val_idx.numpy()]
    y_val = y[val_idx.numpy()]
    
    LOGGER.info(f"特征维度: {X_train.shape[1]}")
    LOGGER.info(f"训练集: {X_train.shape[0]} 样本, 正样本: {(y_train==1).sum()} ({(y_train==1).mean()*100:.2f}%)")
    LOGGER.info(f"验证集: {X_val.shape[0]} 样本, 正样本: {(y_val==1).sum()} ({(y_val==1).mean()*100:.2f}%)")
    
    # LightGBM 参数（针对极不平衡数据优化）
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    
    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'num_leaves': 127,  # 较大的树，捕捉复杂模式
        'max_depth': 9,
        'learning_rate': 0.05,
        'feature_fraction': 0.85,  # 每棵树使用85%特征
        'bagging_fraction': 0.80,  # 每轮使用80%样本
        'bagging_freq': 5,
        'min_child_samples': 30,
        'min_child_weight': 1e-3,
        'reg_alpha': 0.1,  # L1 正则
        'reg_lambda': 0.1,  # L2 正则
        'scale_pos_weight': min(pos_weight, 15),  # 正样本权重，上限15
        'verbose': 1,
        'seed': cfg.experiment.seed,
        'n_jobs': -1,  # 使用所有CPU核心
    }
    
    LOGGER.info(f"LightGBM 参数: scale_pos_weight={params['scale_pos_weight']:.2f}")
    
    # 创建数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 训练
    LOGGER.info("开始训练...")
    model = lgb.train(
        params,
        train_data,
        num_boost_round=3000,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=150),
            lgb.log_evaluation(period=100),
        ]
    )
    
    # 验证
    LOGGER.info("\n" + "=" * 70)
    LOGGER.info("训练完成，评估结果：")
    LOGGER.info("=" * 70)
    
    train_pred = model.predict(X_train, num_iteration=model.best_iteration)
    train_auc = roc_auc_score(y_train, train_pred)
    LOGGER.info(f"训练集 AUC: {train_auc:.6f}")
    
    val_pred = model.predict(X_val, num_iteration=model.best_iteration)
    val_auc = roc_auc_score(y_val, val_pred)
    LOGGER.info(f"⭐ 验证集 AUC: {val_auc:.6f}")
    LOGGER.info(f"最佳迭代: {model.best_iteration}")
    
    # 特征重要性
    importance = model.feature_importance(importance_type='gain')
    top_k = 10
    top_idx = importance.argsort()[-top_k:][::-1]
    LOGGER.info(f"\nTop {top_k} 重要特征:")
    for i, idx in enumerate(top_idx, 1):
        LOGGER.info(f"  {i}. Feature_{idx}: {importance[idx]:.0f}")
    
    # 保存模型
    model_path = Path("models/checkpoints/lightgbm_best.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    LOGGER.info(f"\n已保存模型: {model_path}")
    
    # 测试集预测
    LOGGER.info("\n测试集预测中...")
    X_test = X[dataset.raw.test_idx.numpy()]
    test_pred = model.predict(X_test, num_iteration=model.best_iteration)
    
    submission = np.stack([1 - test_pred, test_pred], axis=1)
    output_path = Path("outputs/submissions/phase1_lightgbm.npy")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, submission.astype(np.float32))
    
    LOGGER.info(f"✅ 已保存预测: {output_path}")
    LOGGER.info(f"   形状: {submission.shape}")
    LOGGER.info(f"   正类概率均值: {test_pred.mean():.4f}")
    LOGGER.info(f"   正类概率标准差: {test_pred.std():.4f}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LightGBM 训练脚本")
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

