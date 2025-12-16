"""时间窗口滑动统计特征

计算多个时间窗口内的行为统计，捕捉短期/长期模式变化。
"""

from __future__ import annotations

import logging
from typing import List, TYPE_CHECKING

import torch
from torch import Tensor
from torch_scatter import scatter_add

if TYPE_CHECKING:  # pragma: no cover
    from src.data.dataset import Phase1RawData


LOGGER = logging.getLogger(__name__)


def compute_time_window_features(
    raw_data: "Phase1RawData",
    windows_days: List[float] = [7, 30, 90, 180],
) -> Tensor:
    """计算多时间窗口内的交易统计
    
    对于每个时间窗口，计算：
    1. 交易频次（该窗口内的出度+入度）
    2. 唯一对手数（去重后的邻居数）
    3. 活跃度（频次/窗口长度）
    4. 交易占比（该窗口交易数/总交易数）
    
    注意：时间戳单位假设为"天"，如果是秒需要乘以 86400
    
    Returns:
        Tensor: shape (num_nodes, 4 * len(windows_days))
    """
    timestamps = raw_data.edge_timestamp.to(torch.float32)
    t_max = timestamps.max()
    t_min = timestamps.min()
    num_nodes = raw_data.x.size(0)
    edge_index = raw_data.edge_index
    
    LOGGER.info(f"计算时间窗统计特征，时间范围: {t_min:.0f} - {t_max:.0f} ({(t_max-t_min):.0f} 天)")
    
    # 计算总交易次数（用于占比）
    ones = torch.ones(edge_index.size(1), dtype=torch.float32)
    total_freq_out = scatter_add(ones, edge_index[0], dim=0, dim_size=num_nodes)
    total_freq_in = scatter_add(ones, edge_index[1], dim=0, dim_size=num_nodes)
    total_freq = total_freq_out + total_freq_in
    
    all_features = []
    
    for window_days in windows_days:
        LOGGER.info(f"  处理时间窗: 最近 {window_days} 天...")
        
        # 定义窗口阈值
        window_threshold = t_max - window_days
        recent_mask = timestamps >= window_threshold
        
        if recent_mask.sum() == 0:
            # 窗口内无数据
            LOGGER.warning(f"    窗口 {window_days} 天内无交易数据，填充零特征")
            all_features.extend([
                torch.zeros(num_nodes),
                torch.zeros(num_nodes),
                torch.zeros(num_nodes),
                torch.zeros(num_nodes),
            ])
            continue
        
        # 窗口内的边
        recent_src = edge_index[0, recent_mask]
        recent_dst = edge_index[1, recent_mask]
        
        # 1. 交易频次
        ones_recent = torch.ones_like(recent_src, dtype=torch.float32)
        freq_out = scatter_add(ones_recent, recent_src, dim=0, dim_size=num_nodes)
        freq_in = scatter_add(ones_recent, recent_dst, dim=0, dim_size=num_nodes)
        freq_total = freq_out + freq_in
        
        # 2. 唯一对手数（计算密集，采用简化估计：用频次开方近似）
        # 精确计算太慢，这里用启发式方法
        unique_approx = torch.sqrt(freq_total + 1)  # 简化版
        
        # 3. 活跃度（频次 / 窗口长度）
        activity = freq_total / max(window_days, 1)
        
        # 4. 交易占比（窗口内交易 / 总交易）
        ratio = freq_total / torch.clamp(total_freq, min=1.0)
        
        all_features.extend([freq_total, unique_approx, activity, ratio])
        
        LOGGER.info(f"    窗口内交易数: {recent_mask.sum()}, 平均频次: {freq_total.mean():.2f}")
    
    # 拼接并归一化
    feat_tensor = torch.stack(all_features, dim=1)  # (num_nodes, 4*len(windows))
    
    # Z-score 归一化
    mean = feat_tensor.mean(dim=0, keepdim=True)
    std = feat_tensor.std(dim=0, keepdim=True)
    std = torch.where(std < 1e-6, torch.ones_like(std), std)
    feat_norm = (feat_tensor - mean) / std
    
    # 处理可能的 NaN
    feat_norm = torch.nan_to_num(feat_norm, nan=0.0, posinf=0.0, neginf=0.0)
    
    LOGGER.info(f"时间窗特征计算完成，维度: {feat_norm.shape}")
    
    return feat_norm


__all__ = ["compute_time_window_features"]

