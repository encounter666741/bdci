"""多模型集成预测脚本。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader

from src.data.dataset import Phase1TemporalDataset
from src.models import GraphSAGEClassifier, TemporalGraphClassifier, DyGFormerClassifier
from src.utils.config import Config, load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _build_model(cfg: Config, dataset: Phase1TemporalDataset, device: torch.device):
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


def _predict_single(
    dataset: Phase1TemporalDataset,
    model_cfg: Config,
    checkpoint: Path,
    device: torch.device,
) -> np.ndarray:
    model, model_type = _build_model(model_cfg, dataset, device)
    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    test_idx = dataset.raw.test_idx
    loader = NeighborLoader(
        dataset.static_data(),
        input_nodes=test_idx,
        batch_size=model_cfg.inference.batch_size,
        num_neighbors=list(model_cfg.training.num_neighbors),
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

    probs = np.array([prob_dict[int(idx)] for idx in test_idx.numpy()], dtype=np.float32)
    return probs


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    if not hasattr(cfg, "ensemble"):
        raise RuntimeError("配置中未定义 ensemble 部分")

    setup_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )

    probs_list: List[np.ndarray] = []
    weights: List[float] = []

    for model_cfg_entry in cfg.ensemble.models:
        model_cfg = load_config(model_cfg_entry["config"])
        checkpoint = Path(model_cfg_entry["checkpoint"])
        weight = model_cfg_entry.get("weight", 1.0)
        LOGGER.info(
            "加载模型 config=%s checkpoint=%s weight=%.3f",
            model_cfg_entry["config"],
            checkpoint,
            weight,
        )

        if not checkpoint.exists():
            raise FileNotFoundError(f"未找到模型权重: {checkpoint}")

        probs = _predict_single(dataset, model_cfg, checkpoint, device)
        probs_list.append(probs)
        weights.append(weight)

    probs_stack = np.stack(probs_list, axis=0)
    weights_arr = np.array(weights, dtype=np.float32)
    weights_arr = weights_arr / weights_arr.sum()
    ensemble_probs = (weights_arr[:, None] * probs_stack).sum(axis=0)

    submission = np.stack([1 - ensemble_probs, ensemble_probs], axis=1)
    out_path = Path(cfg.ensemble.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, submission.astype(np.float32))

    LOGGER.info("集成预测完成，结果保存在 %s", out_path)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="多模型集成推理脚本")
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

