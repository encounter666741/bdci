"""Phase1 数据集加载与转换工具。

该模块主要负责：

1. 从官方 `.npz` 数据文件读取原始数组。
2. 将数据转换为 PyTorch/PyG 生态常用的张量格式。
3. 构建静态图 `Data` 对象与时序图 `TemporalData` 对象，便于后续模型训练。

考虑到数据规模巨大（约 400 万节点、近 500 万条边），实现中特别注意了：

- 使用 `numpy.memmap`（通过 `np.load(..., mmap_mode="r")`）降低内存消耗；
- 惰性构建图对象，避免在未使用时占用大量内存；
- 提供基础的时间戳归一化与边类型编码方法，后续可根据实验需要替换更复杂的特征工程。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch_scatter import scatter_max

try:
    from torch_geometric.data import Data, TemporalData
except ImportError as exc:  # pragma: no cover - 仅在缺少 PyG 时触发
    raise ImportError(
        "未找到 torch-geometric，请先安装：pip install torch-geometric"
    ) from exc


@dataclass
class Phase1RawData:
    """以张量形式保存的 Phase1 原始数据。"""

    x: Tensor
    y: Tensor
    edge_index: Tensor
    edge_type: Tensor
    edge_timestamp: Tensor
    train_idx: Tensor
    test_idx: Tensor

    @property
    def num_nodes(self) -> int:
        return self.x.size(0)

    @property
    def num_edges(self) -> int:
        return self.edge_index.size(1)


def _ensure_tensor(array: np.ndarray, *, dtype: Optional[torch.dtype] = None) -> Tensor:
    """将 Numpy 数组安全地转换为张量。"""

    tensor = torch.as_tensor(array)
    if dtype is not None:
        tensor = tensor.to(dtype)
    return tensor


def load_phase1_npz(
    npz_path: Path | str,
    *,
    feature_dtype: torch.dtype = torch.float32,
    label_dtype: torch.dtype = torch.long,
    mmap: bool = True,
) -> Phase1RawData:
    """读取官方提供的 `phase1_gdata.npz`。"""

    path = Path(npz_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到数据文件: {path}")

    load_kwargs: Dict[str, object] = {"allow_pickle": False}
    if mmap:
        load_kwargs["mmap_mode"] = "r"

    with np.load(path, **load_kwargs) as data:
        x = _ensure_tensor(data["x"], dtype=feature_dtype)
        y = _ensure_tensor(data["y"], dtype=label_dtype).view(-1)
        # 官方给出的 edge_index 为 (N_edge, 2)，需要转置为 (2, N_edge)
        edge_index_np = np.asarray(data["edge_index"], dtype=np.int64).T
        edge_index = _ensure_tensor(edge_index_np, dtype=torch.long)
        edge_type = _ensure_tensor(data["edge_type"], dtype=torch.long).view(-1)
        edge_timestamp = _ensure_tensor(
            data["edge_timestamp"], dtype=torch.long
        ).view(-1)
        train_idx = _ensure_tensor(data["train_mask"], dtype=torch.long)
        test_idx = _ensure_tensor(data["test_mask"], dtype=torch.long)

    return Phase1RawData(
        x=x,
        y=y,
        edge_index=edge_index,
        edge_type=edge_type,
        edge_timestamp=edge_timestamp,
        train_idx=train_idx,
        test_idx=test_idx,
    )


def _normalize_timestamp(timestamps: Tensor) -> Tensor:
    """对时间戳做 min-max 归一化，并转换为 float32。"""

    timestamps = timestamps.to(torch.float32)
    t_min = torch.min(timestamps)
    t_max = torch.max(timestamps)
    if t_max == t_min:
        return torch.zeros_like(timestamps)
    return (timestamps - t_min) / (t_max - t_min)


class Phase1TemporalDataset:
    """Phase1 数据集的高级封装。"""

    def __init__(
        self,
        raw_data: Phase1RawData,
        *,
        build_temporal: bool = True,
        build_static: bool = True,
        feature_config: object | None = None,
    ) -> None:
        self.raw = raw_data
        self._temporal_data: Optional[TemporalData] = None
        self._static_data: Optional[Data] = None
        self._node_latest_ts: Optional[Tensor] = None
        self._node_recency: Optional[Tensor] = None
        self._node_features: Optional[Tensor] = None
        self._feature_config = feature_config

        if build_temporal:
            self._temporal_data = self._create_temporal_data()
        if build_static:
            self._static_data = self._create_static_data()

    @property
    def num_edge_types(self) -> int:
        return int(self.raw.edge_type.max().item()) + 1

    @classmethod
    def from_npz(
        cls,
        npz_path: Path | str,
        *,
        feature_config: object | None = None,
        **kwargs,
    ) -> "Phase1TemporalDataset":
        raw = load_phase1_npz(npz_path)
        return cls(raw, feature_config=feature_config, **kwargs)

    def node_features(self) -> Tensor:
        if self._node_features is not None:
            return self._node_features

        base_feat = self.raw.x

        if self._feature_config is None:
            self._node_features = base_feat
            return self._node_features

        from src.features import build_temporal_node_features  # 延迟导入避免循环

        extra_feat = build_temporal_node_features(self.raw, self._feature_config)
        if extra_feat.numel() == 0:
            self._node_features = base_feat
        else:
            if extra_feat.size(0) != base_feat.size(0):
                raise ValueError("特征工程输出的节点数量与原始特征不一致")
            self._node_features = torch.cat([base_feat, extra_feat], dim=1)
        return self._node_features

    def temporal_data(self) -> TemporalData:
        if self._temporal_data is None:
            self._temporal_data = self._create_temporal_data()
        return self._temporal_data

    def static_data(self) -> Data:
        if self._static_data is None:
            self._static_data = self._create_static_data()
        return self._static_data

    def node_latest_timestamp(self) -> Tensor:
        if self._node_latest_ts is not None:
            return self._node_latest_ts

        num_nodes = self.raw.x.size(0)
        timestamps = self.raw.edge_timestamp
        src_ts, _ = scatter_max(
            timestamps, self.raw.edge_index[0], dim=0, dim_size=num_nodes
        )
        dst_ts, _ = scatter_max(
            timestamps, self.raw.edge_index[1], dim=0, dim_size=num_nodes
        )
        latest = torch.maximum(src_ts, dst_ts)
        self._node_latest_ts = latest
        return latest

    def node_recency(self) -> Tensor:
        if self._node_recency is not None:
            return self._node_recency

        latest = self.node_latest_timestamp().to(torch.float32)
        t_min = latest.min()
        t_max = latest.max()
        if t_max == t_min:
            recency = torch.zeros_like(latest)
        else:
            recency = (latest - t_min) / (t_max - t_min)
        self._node_recency = recency
        return recency

    # ------------------------------------------------------------------
    # internal helpers
    # ------------------------------------------------------------------
    def _create_temporal_data(self) -> TemporalData:
        # 根据时间戳对边排序，便于时序模型训练
        sort_idx = torch.argsort(self.raw.edge_timestamp)
        src = self.raw.edge_index[0, sort_idx]
        dst = self.raw.edge_index[1, sort_idx]
        t = self.raw.edge_timestamp[sort_idx]
        edge_type = self.raw.edge_type[sort_idx]

        # 消息特征：简单拼接边类型 + 归一化时间，可在此处替换为更复杂的特征工程
        time_feat = _normalize_timestamp(t).unsqueeze(1)
        edge_type_feat = torch.nn.functional.one_hot(
            edge_type, num_classes=self.num_edge_types
        ).to(torch.float32)
        msg = torch.cat([edge_type_feat, time_feat], dim=1)

        data = TemporalData(
            src=src,
            dst=dst,
            t=time_feat.squeeze(1),
            msg=msg,
            y=self.raw.y,
            train_mask=self.raw.train_idx,
            test_mask=self.raw.test_idx,
            node_feat=self.node_features(),
        )
        return data

    def _create_static_data(self) -> Data:
        edge_attr = torch.stack(
            [
                self.raw.edge_type.to(torch.float32),
                _normalize_timestamp(self.raw.edge_timestamp),
            ],
            dim=1,
        )

        data = Data(
            x=self.node_features(),
            edge_index=self.raw.edge_index,
            edge_attr=edge_attr,
            y=self.raw.y,
        )

        data.train_idx = self.raw.train_idx
        data.test_idx = self.raw.test_idx
        return data

    # ------------------------------------------------------------------
    # split utilities
    # ------------------------------------------------------------------
    def train_val_split(
        self,
        val_ratio: float = 0.1,
        seed: int = 42,
    ) -> Tuple[Tensor, Tensor]:
        """在官方 train_idx 上进一步切分出验证集。
        
        注意：为保证训练与评估划分一致，使用固定 seed。
        若想使用配置中的随机种子，请在调用时传入 cfg.experiment.seed。
        """

        if not 0.0 < val_ratio < 1.0:
            raise ValueError("val_ratio 应处于 (0, 1) 之间")

        train_idx = self.raw.train_idx
        num_train = train_idx.numel()
        num_val = int(num_train * val_ratio)

        generator = torch.Generator().manual_seed(seed)
        perm = torch.randperm(num_train, generator=generator)
        val_mask = perm[:num_val]
        train_mask = perm[num_val:]

        return train_idx[train_mask], train_idx[val_mask]

