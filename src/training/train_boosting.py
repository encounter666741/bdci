# -*- coding: utf-8 -*-
"""
树模型基线训练脚本（强化版）

能力：
- 构建 baseline 结构特征，并可拼接额外节点特征（Node2Vec、GNN 预测等）。
- 采用 Stratified K-Fold 交叉验证与分块采样策略，提升鲁棒性。
- 支持多种树模型（HistGB/XGBoost/LightGBM）并基于 AUC 加权融合。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.data.dataset import Phase1TemporalDataset
from src.features import BaselineFeatureInputs, build_full_baseline_features
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train enhanced baseline boosting models with handcrafted + extra features"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgraph_phase1.yaml",
        help="配置文件路径（用于 npz 路径与数据拆分参数）",
    )
    parser.add_argument(
        "--npz",
        type=str,
        default=None,
        help="可选，显式指定 npz 路径；缺省读取配置文件中的路径",
    )
    parser.add_argument(
        "--extra-node-feats",
        type=str,
        nargs="*",
        default=None,
        help="额外节点特征文件路径（npy/npz），将按列拼接到特征矩阵中",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/baseline_boosting",
        help="结果输出目录",
    )
    parser.add_argument(
        "--num-neg-chunks",
        type=int,
        default=9,
        help="负样本分块数量（每块与全部正样本组合训练一次）",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2025,
        help="全局随机种子",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=5,
        help="Stratified K-Fold 折数",
    )
    parser.add_argument(
        "--model-types",
        type=str,
        nargs="*",
        default=["HistGB", "XGBoost", "LightGBM"],
        help="参与训练的树模型类型，可选值：HistGB / XGBoost / LightGBM",
    )
    return parser.parse_args()


def _prepare_dataset(
    args: argparse.Namespace, cfg
) -> Tuple[Phase1TemporalDataset, Dict[str, np.ndarray]]:
    LOGGER.info("加载数据并构建基线特征...")

    npz_path = args.npz or cfg.data.npz_path
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        npz_path,
        feature_config=feature_cfg if getattr(feature_cfg, "enable", False) else None,
        build_temporal=False,
    )

    raw = dataset.raw
    num_nodes = raw.num_nodes
    edge_index = raw.edge_index.t().cpu().numpy()
    edge_type = raw.edge_type.cpu().numpy()
    edge_timestamp = raw.edge_timestamp.cpu().numpy()

    base_feat = raw.x.cpu().numpy().astype(np.float32)

    inputs = BaselineFeatureInputs(
        num_nodes=num_nodes,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_timestamp=edge_timestamp,
    )

    full_feat = build_full_baseline_features(inputs, base_feat)
    extra_paths = args.extra_node_feats or []
    if extra_paths:
        extra_list = []
        for path in extra_paths:
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"未找到额外特征文件: {p}")
            LOGGER.info("加载额外特征文件: %s", p)
            if p.suffix.lower() == ".npy":
                arr = np.load(p)
            elif p.suffix.lower() == ".npz":
                with np.load(p) as data:
                    if "arr_0" in data:
                        arr = data["arr_0"]
                    elif "features" in data:
                        arr = data["features"]
                    else:
                        raise ValueError(f"npz 文件 {p} 缺少可识别的键")
            else:
                raise ValueError(f"不支持的额外特征格式: {p}")
            if arr.shape[0] != num_nodes:
                raise ValueError(
                    f"额外特征 {p} 节点数 {arr.shape[0]} 与图节点数 {num_nodes} 不一致"
                )
            extra_list.append(arr.astype(np.float32))
        if extra_list:
            full_feat = np.concatenate([full_feat] + extra_list, axis=1)
            LOGGER.info("整合额外特征后，节点特征维度=%d", full_feat.shape[1])

    arrays = {
        "features": full_feat,
        "labels": raw.y.cpu().numpy().astype(np.int64),
        "train_idx": raw.train_idx.cpu().numpy(),
        "test_idx": raw.test_idx.cpu().numpy(),
    }
    return dataset, arrays


def _create_balanced_chunks(
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    num_chunks: int,
    seed: int,
) -> List[np.ndarray]:
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise RuntimeError("正负样本数量不足，无法进行分块采样")

    rng = np.random.default_rng(seed)
    neg_idx = neg_idx.copy()
    rng.shuffle(neg_idx)

    chunk_size = max(len(pos_idx), 1)
    neg_chunks: List[np.ndarray] = [
        neg_idx[i : i + chunk_size] for i in range(0, len(neg_idx), chunk_size)
    ]
    neg_chunks = [chunk for chunk in neg_chunks if len(chunk) >= chunk_size // 2]
    if not neg_chunks:
        raise RuntimeError("负样本数量过少，无法构建训练子集")

    return neg_chunks[:num_chunks]


def _build_models(model_types: List[str]) -> List[Tuple[str, object]]:
    model_map = {
        "HistGB": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=400,
            max_bins=255,
            l2_regularization=1.0,
            validation_fraction=None,
            random_state=2025,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            max_depth=8,
            n_estimators=500,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5,
            reg_lambda=1.0,
            reg_alpha=0.0,
            n_jobs=8,
            verbosity=0,
            random_state=2025,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=63,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_samples=60,
            random_state=2025,
            n_jobs=8,
            class_weight=None,
        ),
    }

    models: List[Tuple[str, object]] = []
    for name in model_types:
        if name not in model_map:
            raise ValueError(f"未知模型类型: {name}")
        models.append((name, model_map[name]))
    return models


def _train_one_fold(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    args: argparse.Namespace,
    *,
    fold_seed: int,
    model_types: List[str],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    LOGGER.info(
        "Fold seed=%d -> 训练样本统计: pos=%d neg=%d",
        fold_seed,
        len(pos_idx),
        len(neg_idx),
    )

    neg_chunks = _create_balanced_chunks(
        pos_idx, neg_idx, args.num_neg_chunks, fold_seed
    )

    models = _build_models(model_types)
    trained_val_probs: List[np.ndarray] = []
    trained_test_probs: List[np.ndarray] = []
    model_names: List[str] = []
    chunk_auc_list: List[float] = []

    chunk_assignments = np.array_split(np.arange(len(neg_chunks)), len(models))

    for (model_name, model), chunk_indices in zip(models, chunk_assignments):
        if len(chunk_indices) == 0:
            continue

        LOGGER.info(
            "  模型 %s -> 训练 %d 个分块 (chunk ids=%s)",
            model_name,
            len(chunk_indices),
            chunk_indices.tolist(),
        )

        for chunk_id in chunk_indices:
            chunk_neg = neg_chunks[int(chunk_id)]
            rng = np.random.default_rng(fold_seed + int(chunk_id) * 17)
            pos_sample = rng.choice(pos_idx, size=len(pos_idx), replace=False)

            chunk_indices_train = np.concatenate([pos_sample, chunk_neg])
            rng.shuffle(chunk_indices_train)

            clf = model.__class__(**model.get_params())
            clf.fit(X_train[chunk_indices_train], y_train[chunk_indices_train])

            if hasattr(clf, "predict_proba"):
                val_prob = clf.predict_proba(X_val)[:, 1]
                test_prob = clf.predict_proba(X_test)[:, 1]
            else:
                val_scores = clf.decision_function(X_val)
                test_scores = clf.decision_function(X_test)
                val_prob = (val_scores - val_scores.min()) / (
                    val_scores.max() - val_scores.min() + 1e-6
                )
                test_prob = (test_scores - test_scores.min()) / (
                    test_scores.max() - test_scores.min() + 1e-6
                )

            auc = roc_auc_score(y_val, val_prob)
            LOGGER.info("    [%s chunk-%d] 验证 AUC=%.6f", model_name, chunk_id, auc)
            chunk_auc_list.append(float(auc))
            LOGGER.debug(
                "    [%s chunk-%d] 分类报告:\n%s",
                model_name,
                chunk_id,
                classification_report(
                    y_val, (val_prob > 0.5).astype(int), digits=4
                ),
            )

            trained_val_probs.append(val_prob)
            trained_test_probs.append(test_prob)
            model_names.append(f"{model_name}_c{int(chunk_id) + 1}")

    val_matrix = np.vstack(trained_val_probs)
    test_matrix = np.vstack(trained_test_probs)

    auc_list = np.array(
        [roc_auc_score(y_val, val_matrix[i]) for i in range(val_matrix.shape[0])],
        dtype=np.float64,
    )
    weights = auc_list / auc_list.sum()

    ensemble_val = np.average(val_matrix, axis=0, weights=weights)
    ensemble_test = np.average(test_matrix, axis=0, weights=weights)
    fold_auc = roc_auc_score(y_val, ensemble_val)

    LOGGER.info("  分块 AUC 权重: %s", np.array2string(weights, precision=4))
    LOGGER.info("  融合后验证 AUC=%.6f", fold_auc)

    fold_info = {
        "chunk_model_names": model_names,
        "chunk_auc": chunk_auc_list,
        "chunk_weights": weights.tolist(),
        "fold_auc": fold_auc,
    }
    return ensemble_val, ensemble_test, fold_info


def main() -> None:
    args = _parse_args()
    setup_logging()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset, arrays = _prepare_dataset(args, cfg)
    features = arrays["features"]
    labels = arrays["labels"]
    train_idx = arrays["train_idx"]
    test_idx = arrays["test_idx"]

    labeled_mask = labels != -100
    labeled_nodes = train_idx[labeled_mask[train_idx]]
    y_labeled = (labels[labeled_nodes] == 1).astype(np.int64)

    LOGGER.info(
        "总标注样本=%d (pos=%d, neg=%d)",
        len(labeled_nodes),
        int(y_labeled.sum()),
        int((y_labeled == 0).sum()),
    )

    skf = StratifiedKFold(
        n_splits=args.n_folds, shuffle=True, random_state=args.random_seed
    )

    oof_preds = np.zeros(len(labeled_nodes), dtype=np.float32)
    fold_ids = np.zeros(len(labeled_nodes), dtype=np.int32)
    test_preds_collection: List[np.ndarray] = []
    fold_reports: List[Dict[str, object]] = []

    X_test = features[test_idx]

    for fold_id, (train_mask, val_mask) in enumerate(
        skf.split(labeled_nodes, y_labeled), start=1
    ):
        LOGGER.info("\n========== Fold %d / %d ==========", fold_id, args.n_folds)
        fold_seed = args.random_seed + fold_id * 31

        fold_train_nodes = labeled_nodes[train_mask]
        fold_val_nodes = labeled_nodes[val_mask]

        X_fold_train = features[fold_train_nodes]
        y_fold_train = y_labeled[train_mask]
        X_fold_val = features[fold_val_nodes]
        y_fold_val = y_labeled[val_mask]

        val_pred, test_pred, fold_info = _train_one_fold(
            X_fold_train,
            y_fold_train,
            X_fold_val,
            y_fold_val,
            X_test,
            args,
            fold_seed=fold_seed,
            model_types=args.model_types,
        )

        oof_preds[val_mask] = val_pred.astype(np.float32)
        fold_ids[val_mask] = fold_id
        test_preds_collection.append(test_pred.astype(np.float32))

        fold_info["fold_id"] = fold_id
        fold_reports.append(fold_info)

    oof_auc = roc_auc_score(y_labeled, oof_preds)
    LOGGER.info("\n========== OOF AUC = %.6f ==========", oof_auc)

    test_preds_array = np.stack(test_preds_collection, axis=0)
    final_test_pred = test_preds_array.mean(axis=0).astype(np.float32)

    metrics = {
        "oof_auc": float(oof_auc),
        "folds": fold_reports,
        "n_folds": args.n_folds,
        "model_types": args.model_types,
        "num_neg_chunks": args.num_neg_chunks,
    }

    metrics_path = output_dir / "baseline_boosting_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    LOGGER.info("已保存验证指标 -> %s", metrics_path)

    preds_path = output_dir / "baseline_boosting_preds.npz"
    np.savez(
        preds_path,
        train_nodes=labeled_nodes,
        test_nodes=test_idx,
        oof_probs=oof_preds,
        test_probs=final_test_pred,
        fold_ids=fold_ids,
    )
    LOGGER.info("已保存预测结果 -> %s", preds_path)

    submission = np.stack([1 - final_test_pred, final_test_pred], axis=1).astype(
        np.float32
    )
    submission_path = output_dir / "submission_baseline.npy"
    np.save(submission_path, submission)
    LOGGER.info("已保存 submission -> %s (shape=%s)", submission_path, submission.shape)


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""
树模型基线训练脚本（复现 baseline notebook 思路）。

主要流程：
1. 从官方 npz 读取数据，构建 baseline 结构特征。
2. 采用多负样本子集 + 全正样本的方式训练 HistGB/XGBoost/LightGBM。
3. 基于验证集 AUC 计算权重，得到融合后的验证/测试预测。
4. 将预测保存至 `outputs/predictions/baseline_boosting_preds.npz`，供 stacking 使用。
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score
from xgboost import XGBClassifier

from src.data.dataset import Phase1TemporalDataset
from src.features import BaselineFeatureInputs, build_full_baseline_features
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train baseline boosting models with handcrafted features"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/dgraph_phase1.yaml",
        help="配置文件路径（用于 npz 路径与数据拆分参数）",
    )
    parser.add_argument(
        "--npz",
        type=str,
        default=None,
        help="可选，自定义 npz 路径；若不提供则读取配置中的路径",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/baseline_boosting",
        help="结果输出目录",
    )
    parser.add_argument(
        "--num-neg-chunks",
        type=int,
        default=9,
        help="负样本分块数量（每块与全部正样本组合训练一次）",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=2025,
        help="随机种子（用于负样本洗牌、正样本采样）",
    )
    return parser.parse_args()


def _prepare_dataset(args: argparse.Namespace, cfg) -> Tuple[Phase1TemporalDataset, Dict[str, np.ndarray]]:
    LOGGER.info("加载数据与构建特征...")

    npz_path = args.npz or cfg.data.npz_path
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        npz_path,
        feature_config=feature_cfg if getattr(feature_cfg, "enable", False) else None,
        build_temporal=False,
    )

    raw = dataset.raw
    num_nodes = raw.num_nodes
    edge_index = raw.edge_index.t().cpu().numpy()
    edge_type = raw.edge_type.cpu().numpy()
    edge_timestamp = raw.edge_timestamp.cpu().numpy()

    base_feat = raw.x.cpu().numpy().astype(np.float32)

    inputs = BaselineFeatureInputs(
        num_nodes=num_nodes,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_timestamp=edge_timestamp,
    )

    full_feat = build_full_baseline_features(inputs, base_feat)

    arrays = {
        "features": full_feat,
        "labels": raw.y.cpu().numpy().astype(np.int64),
        "train_idx": raw.train_idx.cpu().numpy(),
        "test_idx": raw.test_idx.cpu().numpy(),
    }

    return dataset, arrays


def _create_balanced_chunks(
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    num_chunks: int,
    seed: int,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    rng.shuffle(neg_idx)

    chunk_size = len(pos_idx)
    neg_chunks: List[np.ndarray] = [
        neg_idx[i: i + chunk_size] for i in range(0, len(neg_idx), chunk_size)
    ]
    neg_chunks = [chunk for chunk in neg_chunks if len(chunk) >= chunk_size // 2]
    if not neg_chunks:
        raise RuntimeError("负样本数量不足，无法构建训练子集")

    return neg_chunks[:num_chunks]


def _build_models() -> List[Tuple[str, object]]:
    models = [
        (
            "HistGB",
            HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=6,
                max_iter=300,
                max_bins=255,
                l2_regularization=1.0,
                validation_fraction=None,
                random_state=2025,
            ),
        ),
        (
            "XGBoost",
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="auc",
                tree_method="hist",
                max_depth=8,
                n_estimators=400,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=5,
                reg_lambda=1.0,
                reg_alpha=0.0,
                n_jobs=8,
                verbosity=0,
                random_state=2025,
            ),
        ),
        (
            "LightGBM",
            LGBMClassifier(
                n_estimators=600,
                learning_rate=0.03,
                num_leaves=63,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=0.1,
                min_child_samples=80,
                random_state=2025,
                n_jobs=8,
                class_weight=None,
            ),
        ),
    ]
    return models


def _train_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    neg_chunks = _create_balanced_chunks(
        pos_idx, neg_idx, args.num_neg_chunks, args.random_seed
    )

    models = _build_models()
    trained_val_probs: List[np.ndarray] = []
    trained_test_probs: List[np.ndarray] = []
    model_names: List[str] = []

    chunk_assignments = np.array_split(np.arange(len(neg_chunks)), len(models))

    for (model_name, model), chunk_indices in zip(models, chunk_assignments):
        if len(chunk_indices) == 0:
            continue

        LOGGER.info(
            "训练模型 %s，共 %d 个子集 (chunks=%s)",
            model_name,
            len(chunk_indices),
            chunk_indices.tolist(),
        )

        for chunk_id in chunk_indices:
            chunk_neg = neg_chunks[int(chunk_id)]
            rng = np.random.default_rng(args.random_seed + chunk_id)
            pos_sample = rng.choice(
                pos_idx, size=len(pos_idx), replace=False
            )

            chunk_indices_train = np.concatenate([pos_sample, chunk_neg])
            rng.shuffle(chunk_indices_train)

            clf = model.__class__(**model.get_params())
            clf.fit(X_train[chunk_indices_train], y_train[chunk_indices_train])

            if hasattr(clf, "predict_proba"):
                val_prob = clf.predict_proba(X_val)[:, 1]
                test_prob = clf.predict_proba(X_test)[:, 1]
            else:
                # should not happen for current models
                val_scores = clf.decision_function(X_val)
                test_scores = clf.decision_function(X_test)
                val_prob = (val_scores - val_scores.min()) / (
                    val_scores.max() - val_scores.min() + 1e-6
                )
                test_prob = (test_scores - test_scores.min()) / (
                    test_scores.max() - test_scores.min() + 1e-6
                )

            auc = roc_auc_score(y_val, val_prob)
            LOGGER.info("  [%s chunk-%d] 验证 AUC=%.6f", model_name, chunk_id, auc)
            LOGGER.info(
                "  [%s chunk-%d] 报告:\n%s",
                model_name,
                chunk_id,
                classification_report(
                    y_val, (val_prob > 0.5).astype(int), digits=4
                ),
            )

            trained_val_probs.append(val_prob)
            trained_test_probs.append(test_prob)
            model_names.append(f"{model_name}_c{int(chunk_id) + 1}")

    val_matrix = np.vstack(trained_val_probs)
    test_matrix = np.vstack(trained_test_probs)

    auc_list = np.array(
        [roc_auc_score(y_val, val_matrix[i]) for i in range(val_matrix.shape[0])],
        dtype=np.float64,
    )
    weights = auc_list / auc_list.sum()

    ensemble_val = np.average(val_matrix, axis=0, weights=weights)
    ensemble_test = np.average(test_matrix, axis=0, weights=weights)

    LOGGER.info("AUC 权重: %s", np.array2string(weights, precision=4))
    LOGGER.info("融合验证 AUC=%.6f", roc_auc_score(y_val, ensemble_val))

    return ensemble_val, ensemble_test, model_names, weights


def main() -> None:
    args = _parse_args()
    setup_logging()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset, arrays = _prepare_dataset(args, cfg)
    features = arrays["features"]
    labels = arrays["labels"]
    train_idx = arrays["train_idx"]
    test_idx = arrays["test_idx"]

    val_ratio = getattr(cfg.data, "val_ratio", 0.1)
    train_split, val_split = dataset.train_val_split(
        val_ratio=val_ratio,
        seed=getattr(cfg.experiment, "seed", 42),
    )

    train_split = train_split.cpu().numpy()
    val_split = val_split.cpu().numpy()

    train_split = train_split[labels[train_split] != -100]
    val_split = val_split[labels[val_split] != -100]

    y_bin = np.zeros_like(labels, dtype=np.int64)
    labeled_mask = labels != -100
    y_bin[labeled_mask] = (labels[labeled_mask] == 1).astype(np.int64)

    X_train = features[train_split]
    y_train = y_bin[train_split]
    X_val = features[val_split]
    y_val = y_bin[val_split]
    X_test = features[test_idx]

    pos_idx = np.where(y_train == 1)[0]
    neg_idx = np.where(y_train == 0)[0]
    LOGGER.info("训练集标签统计: pos=%d neg=%d", len(pos_idx), len(neg_idx))

    ensemble_val, ensemble_test, model_names, weights = _train_models(
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        pos_idx,
        neg_idx,
        args,
    )

    results = {
        "val_auc": roc_auc_score(y_val, ensemble_val),
        "val_report": classification_report(
            y_val, (ensemble_val > 0.5).astype(int), digits=4, output_dict=True
        ),
        "model_names": model_names,
        "weights": weights.tolist(),
        "val_ratio": val_ratio,
    }

    metrics_path = output_dir / "baseline_boosting_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    LOGGER.info("已保存验证指标 -> %s", metrics_path)

    preds_path = output_dir / "baseline_boosting_preds.npz"
    np.savez(
        preds_path,
        val_nodes=val_split,
        test_nodes=test_idx,
        val_probs=ensemble_val.astype(np.float32),
        test_probs=ensemble_test.astype(np.float32),
        model_names=np.array(model_names),
        weights=weights.astype(np.float32),
    )
    LOGGER.info("已保存预测结果 -> %s", preds_path)

    submission = np.stack([1 - ensemble_test, ensemble_test], axis=1).astype(np.float32)
    submission_path = output_dir / "submission_baseline.npy"
    np.save(submission_path, submission)
    LOGGER.info("已保存 submission -> %s (shape=%s)", submission_path, submission.shape)

    LOGGER.info("baseline 树模型训练完成。")


if __name__ == "__main__":
    main()


