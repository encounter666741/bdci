"""日志工具。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logging(log_file: Optional[str | Path] = None) -> None:
    """初始化 logging 模块。"""

    handlers = [logging.StreamHandler()]

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(path, encoding="utf-8"))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        handlers=handlers,
    )

