"""YAML 配置加载工具。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class Config:
    """简单的配置包装器，支持属性访问。"""

    _data: Dict[str, Any]

    def __getattr__(self, item: str) -> Any:
        if item in self._data:
            value = self._data[item]
            if isinstance(value, dict):
                return Config(value)
            return value
        raise AttributeError(item)

    def __getitem__(self, item: str) -> Any:
        return self.__getattr__(item)

    def to_dict(self) -> Dict[str, Any]:
        return self._data


def load_config(path: str | Path) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"未找到配置文件: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return Config(data)

