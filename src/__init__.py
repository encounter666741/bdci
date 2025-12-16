"""2025 CCF BDCI DGraph 金融反欺诈解决方案源代码包。"""

from importlib import metadata

__all__ = ["__version__"]


def __version__() -> str:
    """返回项目版本号，若未安装则返回 unknown。"""

    try:
        return metadata.version("bdci_dgraph")
    except metadata.PackageNotFoundError:
        return "unknown"

