"""图结构中心性特征计算

针对大规模图（400万节点）优化，使用采样策略加速计算。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import networkx as nx
import torch
from torch import Tensor
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx, to_undirected

if TYPE_CHECKING:  # pragma: no cover
    from src.data.dataset import Phase1RawData


LOGGER = logging.getLogger(__name__)


def compute_centrality_features(
    raw_data: "Phase1RawData",
    max_nodes_for_full: int = 100000,
    betweenness_sample_k: int = 3000,
) -> Tensor:
    """计算图中心性特征
    
    特征包括：
    1. PageRank（全图，快速）
    2. Betweenness Centrality（采样，慢）
    3. Clustering Coefficient（全图，中速）
    4. Core Number（全图，快速）
    5. Closeness Centrality（采样，慢）
    
    Returns:
        Tensor: shape (num_nodes, 5)
    """
    num_nodes = raw_data.x.size(0)
    edge_index = raw_data.edge_index
    
    LOGGER.info(f"开始计算中心性特征，节点数: {num_nodes}, 边数: {edge_index.size(1)}")
    
    # 转为无向图（NetworkX 格式）
    edge_index_undir = to_undirected(edge_index)
    G_data = Data(edge_index=edge_index_undir, num_nodes=num_nodes)
    G = to_networkx(G_data, to_undirected=True)
    
    LOGGER.info(f"NetworkX 图构建完成，节点: {G.number_of_nodes()}, 边: {G.number_of_edges()}")
    
    features = {}
    
    # 1. PageRank（快速，可全图）
    try:
        LOGGER.info("计算 PageRank...")
        pr = nx.pagerank(G, alpha=0.85, max_iter=100, tol=1e-4)
        features['pagerank'] = torch.tensor([pr.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float32)
        LOGGER.info(f"  PageRank 完成，均值={features['pagerank'].mean():.6f}")
    except Exception as e:
        LOGGER.warning(f"PageRank 计算失败: {e}，使用零向量")
        features['pagerank'] = torch.zeros(num_nodes, dtype=torch.float32)
    
    # 2. Betweenness Centrality（采样，否则太慢）
    try:
        LOGGER.info(f"计算 Betweenness Centrality（采样 k={betweenness_sample_k}）...")
        bc = nx.betweenness_centrality(G, k=min(betweenness_sample_k, num_nodes))
        features['betweenness'] = torch.tensor([bc.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float32)
        LOGGER.info(f"  Betweenness 完成，均值={features['betweenness'].mean():.6f}")
    except Exception as e:
        LOGGER.warning(f"Betweenness 计算失败: {e}，使用零向量")
        features['betweenness'] = torch.zeros(num_nodes, dtype=torch.float32)
    
    # 3. Clustering Coefficient（中速）
    try:
        LOGGER.info("计算 Clustering Coefficient...")
        clustering = nx.clustering(G)
        features['clustering'] = torch.tensor([clustering.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float32)
        LOGGER.info(f"  Clustering 完成，均值={features['clustering'].mean():.6f}")
    except Exception as e:
        LOGGER.warning(f"Clustering 计算失败: {e}，使用零向量")
        features['clustering'] = torch.zeros(num_nodes, dtype=torch.float32)
    
    # 4. Core Number（k-core，快速）
    try:
        LOGGER.info("计算 Core Number...")
        core_num = nx.core_number(G)
        features['core_number'] = torch.tensor([core_num.get(i, 0) for i in range(num_nodes)], dtype=torch.float32)
        LOGGER.info(f"  Core Number 完成，最大核数={features['core_number'].max():.0f}")
    except Exception as e:
        LOGGER.warning(f"Core Number 计算失败: {e}，使用零向量")
        features['core_number'] = torch.zeros(num_nodes, dtype=torch.float32)
    
    # 5. Closeness Centrality（采样，慢）
    try:
        if num_nodes <= max_nodes_for_full:
            LOGGER.info("计算 Closeness Centrality（全图）...")
            closeness = nx.closeness_centrality(G)
        else:
            LOGGER.info(f"计算 Closeness Centrality（采样 k={betweenness_sample_k}）...")
            # 大图采样计算
            sampled_nodes = torch.randperm(num_nodes)[:betweenness_sample_k].tolist()
            closeness_partial = {}
            for node in sampled_nodes:
                try:
                    closeness_partial[node] = nx.closeness_centrality(G, u=node)
                except:
                    closeness_partial[node] = 0.0
            closeness = closeness_partial
        
        features['closeness'] = torch.tensor([closeness.get(i, 0.0) for i in range(num_nodes)], dtype=torch.float32)
        LOGGER.info(f"  Closeness 完成，均值={features['closeness'].mean():.6f}")
    except Exception as e:
        LOGGER.warning(f"Closeness 计算失败: {e}，使用零向量")
        features['closeness'] = torch.zeros(num_nodes, dtype=torch.float32)
    
    # 归一化
    LOGGER.info("归一化中心性特征...")
    feat_list = []
    for name in ['pagerank', 'betweenness', 'clustering', 'core_number', 'closeness']:
        f = features[name]
        # Z-score 归一化
        mean = f.mean()
        std = f.std()
        if std < 1e-6:
            f_norm = torch.zeros_like(f)
        else:
            f_norm = (f - mean) / std
        feat_list.append(f_norm.unsqueeze(1))
    
    result = torch.cat(feat_list, dim=1)  # (num_nodes, 5)
    LOGGER.info(f"中心性特征计算完成，维度: {result.shape}")
    
    return result


__all__ = ["compute_centrality_features"]

