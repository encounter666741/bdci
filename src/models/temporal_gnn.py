"""针对 DGraph 金融反欺诈的图表示学习模型。"""

from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class TimeEncode(nn.Module):
    """将标量时间戳编码为高维向量。"""

    def __init__(self, time_dim: int) -> None:
        super().__init__()
        if time_dim % 2 != 0:
            raise ValueError("time_dim 必须为偶数，以匹配正余弦编码")
        freq = torch.logspace(start=0.0, end=9.0, steps=time_dim // 2)
        self.register_buffer("freq", freq)

    def forward(self, timestamps: Tensor) -> Tensor:
        ts = timestamps * self.freq  # (E, time_dim//2)
        sin = torch.sin(ts)
        cos = torch.cos(ts)
        return torch.cat([sin, cos], dim=-1)


class TemporalGraphEncoder(nn.Module):
    """TransformerConv 堆叠的编码器，可用于分类或自监督任务。"""

    def __init__(
        self,
        in_channels: int,
        num_edge_types: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        time_dim: int = 64,
    ) -> None:
        super().__init__()

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        edge_type_dim = max(hidden_dim // 2, num_heads)
        self.edge_type_emb = nn.Embedding(num_edge_types, edge_type_dim)
        
        self.time_encoder = TimeEncode(time_dim)
        edge_input_dim = edge_type_dim + time_dim

        convs: List[TransformerConv] = []
        for _ in range(num_layers):
            convs.append(
                TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // num_heads,
                    heads=num_heads,
                    dropout=dropout,
                    edge_dim=edge_input_dim,
                    beta=True,
                )
            )

        self.convs = nn.ModuleList(convs)
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in convs])
        self.dropout = nn.Dropout(dropout)

    def _edge_features(self, edge_attr: Tensor) -> Tensor:
        if edge_attr.size(1) != 2:
            raise ValueError("edge_attr 应包含 [edge_type, normalized_time]")
        edge_type = edge_attr[:, 0].long()
        edge_time = edge_attr[:, 1].unsqueeze(-1)
        return torch.cat(
            [self.edge_type_emb(edge_type), self.time_encoder(edge_time)], dim=-1
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        node_feat = self.node_encoder(x)
        edge_feat = self._edge_features(edge_attr)

        h = node_feat
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index, edge_feat)
            h = self.dropout(norm(h_next))
        return h

    def forward_with_edges(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor
    ) -> Tuple[Tensor, Tensor]:
        edge_feat = self._edge_features(edge_attr)
        node_feat = self.node_encoder(x)
        h = node_feat
        for conv, norm in zip(self.convs, self.norms):
            h_next = conv(h, edge_index, edge_feat)
            h = self.dropout(norm(h_next))
        return h, edge_feat


class TemporalGraphClassifier(nn.Module):
    """分类头封装，支持加载自监督得到的编码器权重。"""

    def __init__(
        self,
        in_channels: int,
        num_edge_types: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        time_dim: int = 64,
    ) -> None:
        super().__init__()

        self.encoder = TemporalGraphEncoder(
            in_channels,
            num_edge_types,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            time_dim=time_dim,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    @property
    def hidden_dim(self) -> int:
        return self.encoder.hidden_dim

    def embeddings(
        self, x: Tensor, edge_index: Tensor, edge_attr: Tensor
    ) -> Tensor:
        return self.encoder(x, edge_index, edge_attr)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        h = self.encoder(x, edge_index, edge_attr)
        return self.classifier(h)


class TemporalGraphMAE(nn.Module):
    """基于掩码属性重建的自监督模型，附加边类型预测任务。"""

    def __init__(self, encoder: TemporalGraphEncoder, num_edge_types: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.mask_token = nn.Parameter(torch.zeros(1, encoder.in_channels))
        self.decoder = nn.Sequential(
            nn.Linear(encoder.hidden_dim, encoder.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoder.hidden_dim, encoder.in_channels),
        )
        self.edge_decoder = nn.Sequential(
            nn.Linear(encoder.hidden_dim * 2, encoder.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(encoder.hidden_dim, num_edge_types),
        )

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Tensor,
        mask: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        if mask.dim() != 1:
            raise ValueError("mask 应为一维索引或布尔张量")

        x_corrupt = x.clone()
        mask_token = self.mask_token.to(x_corrupt.dtype)
        if mask.dtype == torch.bool:
            x_corrupt[mask] = mask_token
        else:
            x_corrupt[mask] = mask_token

        h = self.encoder(x_corrupt, edge_index, edge_attr)
        recon = self.decoder(h)

        mask_idx = mask.nonzero(as_tuple=False).view(-1)
        target = x[mask_idx]
        pred = recon[mask_idx]

        src, dst = edge_index
        edge_feat = torch.cat([h[src], h[dst]], dim=-1)
        edge_logits = self.edge_decoder(edge_feat)
        edge_labels = edge_attr[:, 0].long()

        return pred, target, edge_logits, edge_labels


class DyGFormerLayer(nn.Module):
    """简化版的 DyGFormer Transformer 层，包含自注意力与前馈网络。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: Tensor) -> Tensor:
        # h: (N, hidden)
        attn_input = self.norm1(h).unsqueeze(0)  # (1, N, hidden)
        attn_output, _ = self.attn(attn_input, attn_input, attn_input)
        h = h + self.dropout(attn_output.squeeze(0))
        ff = self.ffn(self.norm2(h))
        h = h + self.dropout(ff)
        return h


class DyGFormerClassifier(nn.Module):
    """基于 TemporalGraphEncoder + Transformer Block 的分类模型。"""

    def __init__(
        self,
        in_channels: int,
        num_edge_types: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        time_dim: int = 64,
        transformer_layers: int = 2,
    ) -> None:
        super().__init__()

        self.encoder = TemporalGraphEncoder(
            in_channels,
            num_edge_types,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            time_dim=time_dim,
        )

        self.transformer_blocks = nn.ModuleList(
            [DyGFormerLayer(hidden_dim, num_heads, dropout) for _ in range(transformer_layers)]
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        h = self.encoder(x, edge_index, edge_attr)
        for block in self.transformer_blocks:
            h = block(h)
        return self.classifier(h)

