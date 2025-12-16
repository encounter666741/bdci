"""时间图特征工程工具。"""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Sequence, TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F
from torch_scatter import scatter_add, scatter_max

if TYPE_CHECKING:  # pragma: no cover - 仅用于类型提示
    from src.data.dataset import Phase1RawData


def _as_dict(config: object | None) -> Dict[str, object]:
    if config is None:
        return {}
    if hasattr(config, "to_dict"):
        return getattr(config, "to_dict")()
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError(f"feature_config 类型不受支持: {type(config)!r}")


def _zscore(feat: Tensor) -> Tensor:
    mean = feat.mean(dim=0, keepdim=True)
    std = feat.std(dim=0, keepdim=True)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    return (feat - mean) / std


def build_temporal_node_features(
    raw_data: "Phase1RawData",
    config: object | None = None,
) -> Tensor:
    """为节点构建时间/结构统计特征。

    特征包含：
    - 入度、出度、总度数的 log1p 归一化值；
    - 时间戳均值/方差、最近活跃度；
    - 多个阈值下的近期交互占比；
    - 边类型分布直方图。
    """

    cfg = _as_dict(config)
    if cfg.get("enable", True) is False:
        return torch.zeros((raw_data.x.size(0), 0), dtype=torch.float32)

    recency_thresholds: Sequence[float] = cfg.get(
        "recency_thresholds", (0.7, 0.9, 0.97)
    )
    normalize: str = cfg.get("normalize", "zscore")
    include_edge_type_hist: bool = cfg.get("include_edge_type_hist", True)
    include_degree_balance: bool = cfg.get("include_degree_balance", True)

    num_nodes = raw_data.x.size(0)
    edge_index = raw_data.edge_index
    src = edge_index[0]
    dst = edge_index[1]

    timestamps = raw_data.edge_timestamp.to(torch.float32)
    t_min = timestamps.min()
    t_max = timestamps.max()
    denom = torch.clamp(t_max - t_min, min=1.0)
    ts_norm = (timestamps - t_min) / denom

    ones = torch.ones_like(src, dtype=torch.float32)
    out_degree = scatter_add(ones, src, dim=0, dim_size=num_nodes)
    in_degree = scatter_add(ones, dst, dim=0, dim_size=num_nodes)
    total_degree = out_degree + in_degree

    log_out = torch.log1p(out_degree)
    log_in = torch.log1p(in_degree)
    log_total = torch.log1p(total_degree)

    ts_sum_out = scatter_add(ts_norm, src, dim=0, dim_size=num_nodes)
    ts_sum_in = scatter_add(ts_norm, dst, dim=0, dim_size=num_nodes)
    ts_sq = ts_norm * ts_norm
    ts_sq_out = scatter_add(ts_sq, src, dim=0, dim_size=num_nodes)
    ts_sq_in = scatter_add(ts_sq, dst, dim=0, dim_size=num_nodes)

    denom_deg = torch.clamp(total_degree, min=1.0)
    mean_ts = (ts_sum_out + ts_sum_in) / denom_deg
    mean_sq = (ts_sq_out + ts_sq_in) / denom_deg
    var_ts = torch.clamp(mean_sq - mean_ts.pow(2), min=0.0)
    std_ts = torch.sqrt(var_ts)

    latest_src, _ = scatter_max(ts_norm, src, dim=0, dim_size=num_nodes)
    latest_dst, _ = scatter_max(ts_norm, dst, dim=0, dim_size=num_nodes)
    latest = torch.maximum(latest_src, latest_dst)
    inactivity = 1.0 - latest  # 数值越大，代表最近无活动

    features = [log_in, log_out, log_total, mean_ts, std_ts, latest, inactivity]

    if include_degree_balance:
        balance = (out_degree - in_degree) / denom_deg
        features.append(balance)

    for threshold in recency_thresholds:
        mask = ts_norm >= threshold
        mask_float = mask.to(torch.float32)
        recent_out = scatter_add(mask_float, src, dim=0, dim_size=num_nodes)
        recent_in = scatter_add(mask_float, dst, dim=0, dim_size=num_nodes)
        recent_ratio = (recent_out + recent_in) / denom_deg
        features.append(recent_ratio)

    if include_edge_type_hist:
        num_edge_types = int(raw_data.edge_type.max().item()) + 1
        edge_type_onehot = F.one_hot(raw_data.edge_type, num_classes=num_edge_types).to(
            torch.float32
        )
        hist = torch.zeros((num_nodes, num_edge_types), dtype=torch.float32)
        hist.index_add_(0, src, edge_type_onehot)
        hist.index_add_(0, dst, edge_type_onehot)
        hist = hist / denom_deg.unsqueeze(1)
        features.append(hist)

    node_features = torch.stack(features[:7], dim=1)
    if include_degree_balance:
        node_features = torch.cat([node_features, features[7].unsqueeze(1)], dim=1)
        hist_start = 8
    else:
        hist_start = 7

    recent_start = hist_start
    recent_end = recent_start + len(recency_thresholds)
    recent_tensor = torch.stack(features[recent_start:recent_end], dim=1)
    node_features = torch.cat([node_features, recent_tensor], dim=1)

    if include_edge_type_hist:
        node_features = torch.cat([node_features, hist], dim=1)

    node_features = torch.nan_to_num(node_features, nan=0.0, posinf=0.0, neginf=0.0)

    if normalize == "zscore":
        node_features = _zscore(node_features)
    elif normalize == "minmax":
        min_val = node_features.min(dim=0, keepdim=True).values
        max_val = node_features.max(dim=0, keepdim=True).values
        denom_mm = torch.clamp(max_val - min_val, min=1e-6)
        node_features = (node_features - min_val) / denom_mm

    return node_features.to(torch.float32)


__all__ = ["build_temporal_node_features"]

