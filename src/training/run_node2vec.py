# -*- coding: utf-8 -*-
"""
Node2Vec 嵌入生成脚本。

使用 torch_geometric 的 Node2Vec 实现，从官方 npz 中构建无向图，训练嵌入并保存为 numpy 数组。
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import torch
from torch_geometric.nn import Node2Vec

from src.data.dataset import load_phase1_npz
from src.utils.logging import setup_logging


LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Node2Vec embeddings")
    parser.add_argument(
        "--npz",
        type=str,
        required=True,
        help="phase1_gdata.npz 路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/features/node2vec.npy",
        help="嵌入输出路径（.npy）",
    )
    parser.add_argument("--embedding-dim", type=int, default=64, help="嵌入维度")
    parser.add_argument("--walk-length", type=int, default=40, help="随机游走长度")
    parser.add_argument("--num-walks", type=int, default=20, help="每个节点的游走次数")
    parser.add_argument("--p", type=float, default=1.0, help="返回超参数 p")
    parser.add_argument("--q", type=float, default=1.0, help="进出超参数 q")
    parser.add_argument("--batch-size", type=int, default=1024, help="训练批大小")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--lr", type=float, default=0.01, help="学习率")
    parser.add_argument(
        "--undirected",
        action="store_true",
        help="是否将图视为无向图（默认保持有向）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="训练设备",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    setup_logging()

    LOGGER.info("加载数据: %s", args.npz)
    raw = load_phase1_npz(args.npz, mmap=True)

    edge_index = raw.edge_index
    if args.undirected:
        edge_index = torch.cat([edge_index, edge_index.flip(0)], dim=1)

    device = torch.device(args.device)
    node2vec = Node2Vec(
        edge_index,
        embedding_dim=args.embedding_dim,
        walk_length=args.walk_length,
        context_size=args.walk_length,
        walks_per_node=args.num_walks,
        p=args.p,
        q=args.q,
        sparse=True,
    ).to(device)

    loader = node2vec.loader(batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.SparseAdam(list(node2vec.parameters()), lr=args.lr)

    LOGGER.info(
        "开始训练 Node2Vec：dim=%d walk_length=%d num_walks=%d epochs=%d",
        args.embedding_dim,
        args.walk_length,
        args.num_walks,
        args.epochs,
    )
    node2vec.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = node2vec.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        LOGGER.info("Epoch %d/%d - loss=%.4f", epoch, args.epochs, total_loss / len(loader))

    try:
        embedding_tensor = node2vec.embedding.weight
    except AttributeError as exc:
        raise RuntimeError(
            "无法访问 Node2Vec 的 embedding 权重，请检查 torch_geometric 版本。"
        ) from exc

    embeddings = embedding_tensor.detach().cpu().numpy().astype(np.float32)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings)
    LOGGER.info("嵌入已保存: %s, shape=%s", output_path, embeddings.shape)


if __name__ == "__main__":
    main()
