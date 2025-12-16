# -*- coding: utf-8 -*-
"""
基于 baseline(1).ipynb 的结构与时间统计特征实现。

该模块提取了 notebook 中的主要特征工程逻辑，并封装为可复用函数，便于后续与
GNN/树模型训练流程集成。实现重点：

1. 使用 numpy/scipy 稀疏矩阵实现大规模图上的邻居统计，保持与 notebook 一致的特征输出。
2. 在计算二阶/三阶邻居统计时，尽量避免显式构建密集矩阵，控制内存占用。
3. 提供单个入口 `build_baseline_struct_features`，返回形状为 (num_nodes, feat_dim) 的
   float32 矩阵，便于与原始节点特征拼接。

注意：该实现依赖 `scipy`，请确保环境已安装 `scipy>=1.9`。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.stats import entropy, kurtosis, skew


LOGGER = logging.getLogger(__name__)


@dataclass
class BaselineFeatureInputs:
    num_nodes: int
    edge_index: np.ndarray  # shape: (num_edges, 2) - (src, dst)
    edge_type: np.ndarray   # shape: (num_edges,)
    edge_timestamp: np.ndarray  # shape: (num_edges,)


def _degrees(edge_index: np.ndarray, num_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
    src, dst = edge_index[:, 0], edge_index[:, 1]
    out_deg = np.bincount(src, minlength=num_nodes).astype(np.float32)
    in_deg = np.bincount(dst, minlength=num_nodes).astype(np.float32)
    return in_deg, out_deg


def _recent_window_features(
    inputs: BaselineFeatureInputs,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_nodes = inputs.num_nodes
    src, dst = inputs.edge_index[:, 0], inputs.edge_index[:, 1]
    timestamps = inputs.edge_timestamp.astype(np.int64)

    max_day = int(timestamps.max())
    win_base = np.array([3, 7, 14, 30, 60, 90, 180], dtype=np.int32)
    win_days = np.concatenate([win_base, max_day - win_base])
    win_threshold = max_day - win_days

    edge_ts = timestamps.reshape(-1, 1)
    mask = edge_ts >= win_threshold.reshape(1, -1)

    nodes_flat = np.concatenate([src, dst])
    mask_flat = np.concatenate([mask, mask], axis=0)

    recent_feats = np.zeros((num_nodes, mask.shape[1]), dtype=np.float32)
    for idx in range(mask.shape[1]):
        recent_feats[:, idx] = np.bincount(
            nodes_flat,
            weights=mask_flat[:, idx].astype(np.float32),
            minlength=num_nodes,
        )

    min_day = np.full(num_nodes, 1e9, dtype=np.float32)
    max_day_node = np.full(num_nodes, -1e9, dtype=np.float32)
    ts_flat = np.concatenate([timestamps, timestamps])
    np.minimum.at(min_day, nodes_flat, ts_flat)
    np.maximum.at(max_day_node, nodes_flat, ts_flat)

    active_span = max_day_node - min_day
    active_span[active_span < 0] = 0

    return recent_feats, min_day, max_day_node


def _edge_type_stats(
    src: np.ndarray,
    dst: np.ndarray,
    edge_type: np.ndarray,
    num_nodes: int,
    num_types: int,
) -> Tuple[np.ndarray, np.ndarray]:
    in_type_count = np.zeros((num_nodes, num_types), dtype=np.float32)
    out_type_count = np.zeros((num_nodes, num_types), dtype=np.float32)
    np.add.at(out_type_count, (src, edge_type), 1)
    np.add.at(in_type_count, (dst, edge_type), 1)

    in_type_ratio = in_type_count / np.maximum(
        in_type_count.sum(axis=1, keepdims=True), 1
    )
    out_type_ratio = out_type_count / np.maximum(
        out_type_count.sum(axis=1, keepdims=True), 1
    )
    return in_type_ratio, out_type_ratio


def _build_sparse_matrices(
    src: np.ndarray,
    dst: np.ndarray,
    num_nodes: int,
) -> Tuple[csr_matrix, csr_matrix, csr_matrix]:
    data = np.ones_like(src, dtype=np.float32)
    a_in = coo_matrix((data, (dst, src)), shape=(num_nodes, num_nodes)).tocsr()
    a_out = coo_matrix((data, (src, dst)), shape=(num_nodes, num_nodes)).tocsr()
    a_all = ((a_in + a_out) > 0).astype(np.float32).tocsr()
    return a_in, a_out, a_all


def _neighbor_stats(
    a_in: csr_matrix,
    a_out: csr_matrix,
    a_all: csr_matrix,
    in_deg: np.ndarray,
    out_deg: np.ndarray,
    max_day_node: np.ndarray,
    recent_active_mask: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    num_in_neighbors = np.array(a_in.sum(axis=1)).flatten()
    num_out_neighbors = np.array(a_out.sum(axis=1)).flatten()
    num_all_neighbors = np.array(a_all.sum(axis=1)).flatten()

    ratio_in_out_neighbors = num_in_neighbors / np.maximum(num_out_neighbors, 1)

    mean_in_deg_neighbors = a_in.dot(in_deg) / np.maximum(num_in_neighbors, 1)
    mean_out_deg_neighbors = a_out.dot(out_deg) / np.maximum(num_out_neighbors, 1)
    mean_neighbor_deg = a_all.dot(in_deg + out_deg) / np.maximum(num_all_neighbors, 1)

    mean_last_active_in_neighbors = (
        a_in.dot(max_day_node) / np.maximum(num_in_neighbors, 1)
    )
    mean_last_active_out_neighbors = (
        a_out.dot(max_day_node) / np.maximum(num_out_neighbors, 1)
    )

    recent_active_in_neighbors = (
        a_in.dot(recent_active_mask) / np.maximum(num_in_neighbors, 1)
    )
    recent_active_out_neighbors = (
        a_out.dot(recent_active_mask) / np.maximum(num_out_neighbors, 1)
    )

    return (
        num_in_neighbors.astype(np.float32),
        num_out_neighbors.astype(np.float32),
        num_all_neighbors.astype(np.float32),
        ratio_in_out_neighbors.astype(np.float32),
        mean_in_deg_neighbors.astype(np.float32),
        mean_out_deg_neighbors.astype(np.float32),
        mean_neighbor_deg.astype(np.float32),
        mean_last_active_in_neighbors.astype(np.float32),
        mean_last_active_out_neighbors.astype(np.float32),
        recent_active_in_neighbors.astype(np.float32),
        recent_active_out_neighbors.astype(np.float32),
    )


def _two_hop_stats(
    a_in: csr_matrix,
    a_out: csr_matrix,
    in_deg: np.ndarray,
    out_deg: np.ndarray,
    max_day_node: np.ndarray,
    recent_active_mask: np.ndarray,
) -> Tuple[np.ndarray, ...]:
    # 为降低计算量，仅在必要时构建 2-hop 矩阵
    LOGGER.info("计算 2-hop 邻居特征...")
    a2_in = a_in @ a_in
    a2_out = a_out @ a_out

    num_2hop_in = np.array(a2_in.sum(axis=1)).flatten()
    num_2hop_out = np.array(a2_out.sum(axis=1)).flatten()

    mean_2hop_in_deg = a2_in.dot(in_deg) / np.maximum(num_2hop_in, 1)
    mean_2hop_out_deg = a2_out.dot(out_deg) / np.maximum(num_2hop_out, 1)

    recent_active_2hop_in = a2_in.dot(recent_active_mask) / np.maximum(num_2hop_in, 1)
    recent_active_2hop_out = a2_out.dot(recent_active_mask) / np.maximum(
        num_2hop_out, 1
    )

    mean_last_active_2hop_in = a2_in.dot(max_day_node) / np.maximum(num_2hop_in, 1)
    mean_last_active_2hop_out = a2_out.dot(max_day_node) / np.maximum(
        num_2hop_out, 1
    )

    return (
        num_2hop_in.astype(np.float32),
        num_2hop_out.astype(np.float32),
        mean_2hop_in_deg.astype(np.float32),
        mean_2hop_out_deg.astype(np.float32),
        recent_active_2hop_in.astype(np.float32),
        recent_active_2hop_out.astype(np.float32),
        mean_last_active_2hop_in.astype(np.float32),
        mean_last_active_2hop_out.astype(np.float32),
    )


def _motif_features(a_in: csr_matrix, a_out: csr_matrix) -> Tuple[np.ndarray, ...]:
    triangles_in_out = np.array((a_in @ a_out).diagonal()).astype(np.float32)
    triangles_out_in = np.array((a_out @ a_in).diagonal()).astype(np.float32)
    triangles_all = np.array(((a_in + a_out) @ (a_in + a_out)).diagonal()).astype(
        np.float32
    )
    return triangles_in_out, triangles_out_in, triangles_all


def _time_features(
    src: np.ndarray,
    dst: np.ndarray,
    timestamps: np.ndarray,
    num_nodes: int,
    global_max: float,
) -> Tuple[np.ndarray, ...]:
    last_edge_out = np.zeros(num_nodes, dtype=np.float32)
    last_edge_in = np.zeros(num_nodes, dtype=np.float32)
    np.maximum.at(last_edge_out, src, timestamps)
    np.maximum.at(last_edge_in, dst, timestamps)

    gap_last_edge_out = global_max - last_edge_out
    gap_last_edge_in = global_max - last_edge_in

    sum_ts_out = np.zeros(num_nodes, dtype=np.float32)
    cnt_out = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(sum_ts_out, src, timestamps)
    np.add.at(cnt_out, src, 1)
    avg_edge_time_out = sum_ts_out / np.maximum(cnt_out, 1)

    sum_ts_in = np.zeros(num_nodes, dtype=np.float32)
    cnt_in = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(sum_ts_in, dst, timestamps)
    np.add.at(cnt_in, dst, 1)
    avg_edge_time_in = sum_ts_in / np.maximum(cnt_in, 1)

    time_decay = np.exp(-(global_max - timestamps) / (global_max + 1e-6)).astype(
        np.float32
    )
    w_out_decay = np.zeros(num_nodes, dtype=np.float32)
    w_in_decay = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(w_out_decay, src, time_decay)
    np.add.at(w_in_decay, dst, time_decay)

    time_weight = timestamps / (global_max + 1e-6)
    w_out = np.zeros(num_nodes, dtype=np.float32)
    w_in = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(w_out, src, time_weight)
    np.add.at(w_in, dst, time_weight)

    return (
        gap_last_edge_in,
        gap_last_edge_out,
        avg_edge_time_in,
        avg_edge_time_out,
        w_in_decay,
        w_out_decay,
        w_in,
        w_out,
    )


def _temporal_trend_features(
    src: np.ndarray,
    dst: np.ndarray,
    timestamps: np.ndarray,
    num_nodes: int,
    deg: np.ndarray,
    global_max: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """计算不同时间窗口下的活动统计与趋势指标。"""

    windows = [7, 30, 90]
    counts = []
    mean_ts = []

    for win in windows:
        threshold = global_max - win
        mask = timestamps >= threshold
        if mask.any():
            src_win = src[mask]
            dst_win = dst[mask]
            nodes_win = np.concatenate([src_win, dst_win])
            weights_win = np.concatenate(
                [timestamps[mask], timestamps[mask]]
            ).astype(np.float32)
            count = np.bincount(nodes_win, minlength=num_nodes).astype(np.float32)
            sum_ts_win = np.bincount(
                nodes_win, weights=weights_win, minlength=num_nodes
            ).astype(np.float32)
            mean_ts_win = sum_ts_win / np.maximum(count, 1.0)
        else:
            count = np.zeros(num_nodes, dtype=np.float32)
            mean_ts_win = np.zeros(num_nodes, dtype=np.float32)

        counts.append(count)
        mean_ts.append(mean_ts_win)

    counts = np.stack(counts, axis=1)  # (num_nodes, len(windows))
    mean_ts = np.stack(mean_ts, axis=1)

    ratio = counts / np.maximum(deg.reshape(-1, 1), 1.0)
    trend_short_mid = counts[:, 0] / np.maximum(counts[:, 1], 1.0)
    trend_mid_long = counts[:, 1] / np.maximum(counts[:, 2], 1.0)
    mean_diff_short_long = mean_ts[:, 0] - mean_ts[:, 2]

    return counts, ratio, mean_ts, trend_short_mid, trend_mid_long, mean_diff_short_long


def build_baseline_struct_features(inputs: BaselineFeatureInputs) -> np.ndarray:
    """构建 baseline notebook 中的结构/时间特征."""

    LOGGER.info("开始构建 baseline 结构特征...")

    num_nodes = inputs.num_nodes
    src = inputs.edge_index[:, 0]
    dst = inputs.edge_index[:, 1]
    timestamps = inputs.edge_timestamp.astype(np.float32)
    num_types = int(inputs.edge_type.max()) + 1

    in_deg, out_deg = _degrees(inputs.edge_index, num_nodes)
    deg = in_deg + out_deg
    deg_diff = out_deg - in_deg

    (
        recent_feats,
        min_day,
        max_day_node,
    ) = _recent_window_features(inputs)

    day_sum = np.bincount(
        np.concatenate([src, dst]),
        weights=np.concatenate([timestamps, timestamps]),
        minlength=num_nodes,
    )
    day_cnt = np.bincount(
        np.concatenate([src, dst]),
        minlength=num_nodes,
    )
    day_mean = day_sum / np.maximum(day_cnt, 1)
    active_span = max_day_node - min_day
    active_span[active_span < 0] = 0

    day_skew = (max_day_node - day_mean) / (active_span + 1e-6)
    deg_norm = deg / np.maximum(day_cnt, 1)

    global_max = float(max_day_node.max())
    time_weighted_deg = np.zeros(num_nodes, dtype=np.float32)
    np.add.at(time_weighted_deg, src, timestamps / (global_max + 1e-6))
    np.add.at(time_weighted_deg, dst, timestamps / (global_max + 1e-6))

    last_active_norm = (max_day_node - min_day.min()) / (
        max_day_node.max() - min_day.min() + 1e-6
    )
    recent_active = (max_day_node > global_max - 30).astype(np.float32)
    active_long = (active_span > np.median(active_span)).astype(np.float32)

    new_feats = np.stack(
        [
            deg,
            deg_diff,
            active_span,
            day_mean,
            day_skew,
            deg_norm,
            time_weighted_deg,
            last_active_norm,
            active_long,
            recent_active,
        ],
        axis=1,
    ).astype(np.float32)

    deg_ratio = out_deg / (in_deg + 1e-6)
    active_span_ratio = active_span / (active_span.max() + 1e-6)
    last_edge = np.zeros(num_nodes, dtype=np.float32)
    np.maximum.at(last_edge, np.concatenate([src, dst]), np.concatenate([timestamps, timestamps]))
    recent_gap = global_max - last_edge
    recent_gap_norm = recent_gap / (global_max + 1e-6)

    deg_squared = deg ** 2
    deg_diff_abs = np.abs(deg_diff)
    span_mean_ratio = active_span / (day_mean + 1e-6)

    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    adj = coo_matrix((np.ones_like(rows), (rows, cols)), shape=(num_nodes, num_nodes))
    mean_neighbor_deg = (
        adj.dot(deg.reshape(-1, 1)).flatten()
        / np.maximum(adj.sum(axis=1).A1, 1)
    ).astype(np.float32)

    sum_ts = np.bincount(
        np.concatenate([src, dst]),
        weights=np.concatenate([timestamps, timestamps]),
        minlength=num_nodes,
    )
    sum_ts2 = np.bincount(
        np.concatenate([src, dst]),
        weights=np.concatenate([timestamps, timestamps]) ** 2,
        minlength=num_nodes,
    )
    cnt_ts = day_cnt
    active_std = np.sqrt(np.maximum(0, sum_ts2 / np.maximum(cnt_ts, 1) - (sum_ts / np.maximum(cnt_ts, 1)) ** 2))
    active_std[cnt_ts == 0] = 0
    deg_rate = deg / np.maximum(active_span, 1e-6)

    deg_skew = np.full(num_nodes, skew(deg.astype(np.float64)), dtype=np.float32)
    deg_kurt = np.full(num_nodes, kurtosis(deg.astype(np.float64)), dtype=np.float32)

    more_feats = np.stack(
        [
            deg_ratio,
            active_span_ratio,
            recent_gap_norm,
            deg_squared,
            deg_diff_abs,
            span_mean_ratio,
            mean_neighbor_deg,
            active_std,
            deg_rate,
            deg_skew,
            deg_kurt,
        ],
        axis=1,
    ).astype(np.float32)

    struct_feats = np.concatenate(
        [
            in_deg.reshape(-1, 1),
            out_deg.reshape(-1, 1),
            recent_feats,
            new_feats,
            more_feats,
            min_day.reshape(-1, 1),
            max_day_node.reshape(-1, 1),
        ],
        axis=1,
    )

    in_type_ratio, out_type_ratio = _edge_type_stats(
        src, dst, inputs.edge_type, num_nodes, num_types
    )

    a_in, a_out, a_all = _build_sparse_matrices(src, dst, num_nodes)

    (
        num_in_neighbors,
        num_out_neighbors,
        num_all_neighbors,
        ratio_in_out_neighbors,
        mean_in_deg_neighbors,
        mean_out_deg_neighbors,
        mean_neighbor_deg_all,
        mean_last_active_in_neighbors,
        mean_last_active_out_neighbors,
        recent_active_in_neighbors,
        recent_active_out_neighbors,
    ) = _neighbor_stats(
        a_in,
        a_out,
        a_all,
        in_deg,
        out_deg,
        max_day_node,
        recent_active,
    )

    (
        num_2hop_in,
        num_2hop_out,
        mean_2hop_in_deg,
        mean_2hop_out_deg,
        recent_active_2hop_in,
        recent_active_2hop_out,
        mean_last_active_2hop_in,
        mean_last_active_2hop_out,
    ) = _two_hop_stats(
        a_in,
        a_out,
        in_deg,
        out_deg,
        max_day_node,
        recent_active,
    )

    (
        gap_last_edge_in,
        gap_last_edge_out,
        avg_edge_time_in,
        avg_edge_time_out,
        w_in_decay,
        w_out_decay,
        w_in,
        w_out,
    ) = _time_features(src, dst, timestamps, num_nodes, global_max)

    time_weighted_deg_in = a_in.dot(w_in + w_out) / np.maximum(num_in_neighbors, 1)
    time_weighted_deg_out = a_out.dot(w_in + w_out) / np.maximum(num_out_neighbors, 1)
    time_weighted_deg_2hop_in = (
        (a_in @ a_in).dot(w_in + w_out) / np.maximum(num_2hop_in, 1)
    )
    time_weighted_deg_2hop_out = (
        (a_out @ a_out).dot(w_in + w_out) / np.maximum(num_2hop_out, 1)
    )

    (
        triangles_in_out,
        triangles_out_in,
        triangles_all,
    ) = _motif_features(a_in, a_out)

    type_entropy_in = entropy(in_type_ratio.T + 1e-6)
    type_entropy_out = entropy(out_type_ratio.T + 1e-6)
    type_var_in = in_type_ratio.var(axis=1)
    type_var_out = out_type_ratio.var(axis=1)

    deg_squared = deg ** 2
    deg_diff_squared = deg_diff ** 2
    deg_log = np.log1p(deg)
    active_span_squared = active_span ** 2

    deg_z = (deg - deg.mean()) / (deg.std() + 1e-6)
    neighbor_deg_z = (mean_neighbor_deg_all - mean_neighbor_deg_all.mean()) / (
        mean_neighbor_deg_all.std() + 1e-6
    )
    active_z = (max_day_node - max_day_node.mean()) / (
        max_day_node.std() + 1e-6
    )

    edge_feats = np.concatenate(
        [
            num_in_neighbors.reshape(-1, 1),
            num_out_neighbors.reshape(-1, 1),
            num_all_neighbors.reshape(-1, 1),
            ratio_in_out_neighbors.reshape(-1, 1),
            mean_in_deg_neighbors.reshape(-1, 1),
            mean_out_deg_neighbors.reshape(-1, 1),
            mean_neighbor_deg_all.reshape(-1, 1),
            mean_last_active_in_neighbors.reshape(-1, 1),
            mean_last_active_out_neighbors.reshape(-1, 1),
            recent_active_in_neighbors.reshape(-1, 1),
            recent_active_out_neighbors.reshape(-1, 1),
            gap_last_edge_in.reshape(-1, 1),
            gap_last_edge_out.reshape(-1, 1),
            avg_edge_time_in.reshape(-1, 1),
            avg_edge_time_out.reshape(-1, 1),
            w_in_decay.reshape(-1, 1),
            w_out_decay.reshape(-1, 1),
            time_weighted_deg_in.reshape(-1, 1),
            time_weighted_deg_out.reshape(-1, 1),
            time_weighted_deg_2hop_in.reshape(-1, 1),
            time_weighted_deg_2hop_out.reshape(-1, 1),
            num_2hop_in.reshape(-1, 1),
            num_2hop_out.reshape(-1, 1),
            mean_2hop_in_deg.reshape(-1, 1),
            mean_2hop_out_deg.reshape(-1, 1),
            recent_active_2hop_in.reshape(-1, 1),
            recent_active_2hop_out.reshape(-1, 1),
            mean_last_active_2hop_in.reshape(-1, 1),
            mean_last_active_2hop_out.reshape(-1, 1),
            triangles_in_out.reshape(-1, 1),
            triangles_out_in.reshape(-1, 1),
            triangles_all.reshape(-1, 1),
            in_type_ratio,
            out_type_ratio,
            type_entropy_in.reshape(-1, 1),
            type_entropy_out.reshape(-1, 1),
            type_var_in.reshape(-1, 1),
            type_var_out.reshape(-1, 1),
            deg_squared.reshape(-1, 1),
            deg_diff_squared.reshape(-1, 1),
            deg_log.reshape(-1, 1),
            active_span_squared.reshape(-1, 1),
            deg_z.reshape(-1, 1),
            neighbor_deg_z.reshape(-1, 1),
            active_z.reshape(-1, 1),
        ],
        axis=1,
    ).astype(np.float32)

    (
        window_counts,
        window_ratio,
        window_mean_ts,
        trend_short_mid,
        trend_mid_long,
        mean_diff_short_long,
    ) = _temporal_trend_features(src, dst, timestamps, num_nodes, deg, global_max)

    temporal_trend_feats = np.concatenate(
        [
            window_counts,
            window_ratio,
            window_mean_ts,
            trend_short_mid.reshape(-1, 1),
            trend_mid_long.reshape(-1, 1),
            mean_diff_short_long.reshape(-1, 1),
        ],
        axis=1,
    ).astype(np.float32)

    struct_feats = np.concatenate([struct_feats, edge_feats], axis=1)
    struct_feats = np.concatenate([struct_feats, temporal_trend_feats], axis=1)

    LOGGER.info("baseline 特征构建完成，shape=%s", struct_feats.shape)
    return struct_feats.astype(np.float32)


def build_full_baseline_features(
    inputs: BaselineFeatureInputs,
    base_features: np.ndarray,
) -> np.ndarray:
    """返回拼接后的完整节点特征矩阵."""

    struct_feats = build_baseline_struct_features(inputs)
    if struct_feats.shape[0] != base_features.shape[0]:
        raise ValueError("baseline 特征与原始特征节点数不匹配")
    return np.concatenate([base_features, struct_feats], axis=1).astype(np.float32)


