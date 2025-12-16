"""训练相关脚本与工具。"""

from .pretrain_mae import main as pretrain_mae_main
from .train_temporal import main as train_temporal_main

__all__ = ["train_temporal_main", "pretrain_mae_main"]

