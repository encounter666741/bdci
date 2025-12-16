"""GraphSAGE 分类器，作为多模型集成的补充模型。"""

from __future__ import annotations

from typing import List

import torch
from torch import Tensor, nn
from torch_geometric.nn import SAGEConv


class GraphSAGEClassifier(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()

        self.convs: List[SAGEConv] = nn.ModuleList()
        self.norms = nn.ModuleList()

        dims = [in_channels] + [hidden_dim] * num_layers
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            self.convs.append(SAGEConv(in_dim, out_dim))
            self.norms.append(nn.BatchNorm1d(out_dim))

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ReLU(inplace=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            h = self.activation(h)
            h = self.dropout(norm(h))
        return self.classifier(h)

    def embeddings(self, x: Tensor, edge_index: Tensor) -> Tensor:
        h = x
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, edge_index)
            h = self.activation(h)
            h = self.dropout(norm(h))
        return h

