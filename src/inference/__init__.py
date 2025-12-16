"""推理脚本集合。"""

from .predict import main as predict_main
from .predict_ensemble import main as predict_ensemble_main

__all__ = ["predict_main", "predict_ensemble_main"]

