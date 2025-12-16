"""基于训练好的模型生成比赛提交文件。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import NeighborLoader

from src.data.dataset import Phase1TemporalDataset
from src.models import GraphSAGEClassifier, TemporalGraphClassifier, DyGFormerClassifier
from src.utils.config import load_config
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    setup_logging()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    feature_cfg = getattr(cfg.data, "feature_engineering", None)
    dataset = Phase1TemporalDataset.from_npz(
        cfg.data.npz_path,
        feature_config=feature_cfg,
    )
    data = dataset.static_data()

    checkpoint = Path("models/checkpoints") / f"{cfg.experiment.name}_best.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"未找到模型权重: {checkpoint}")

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
    state_dict = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    test_idx = dataset.raw.test_idx
    loader = NeighborLoader(
        data,
        input_nodes=test_idx,
        batch_size=cfg.inference.batch_size,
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

    # 按照 test_idx 原始顺序输出
    probs = np.array([prob_dict[int(idx)] for idx in test_idx.numpy()], dtype=np.float32)
    submission = np.stack([1 - probs, probs], axis=1)

    out_path = Path(cfg.inference.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, submission)

    LOGGER.info("预测完成，结果保存在 %s", out_path)

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="单模型推理脚本")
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

