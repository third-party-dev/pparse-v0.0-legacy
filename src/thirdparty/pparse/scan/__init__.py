"""Recursive scanning: identify and parse everything under a path (PLAN-scanner).

    from thirdparty.pparse.scan import Scanner, ScanConfig

    result = Scanner(ScanConfig(parsers=["safetensors", "safetensors.index", "pytorch", "zip"],
                                memory_limit="12G")).scan("/path/to/repo")
    result.root            # the Extraction tree
    list(result.report)    # one record per entry (+ events)

This package uses only the public API of ``thirdparty.pparse.lib`` so it can
move to its own package later (PLAN-scanner §10).
"""

from .config import ScanConfig, parse_size
from .governor import Governor, rss_bytes
from .report import Report
from .scanner import GroupInfo, LoadLimitReached, Scanner, ScanResult

__all__ = [
    "ScanConfig",
    "parse_size",
    "Governor",
    "rss_bytes",
    "Report",
    "GroupInfo",
    "LoadLimitReached",
    "Scanner",
    "ScanResult",
    "scan",
]


def scan(path: str, **config: object) -> ScanResult:
    """Scan ``path`` with ``ScanConfig(**config)``."""
    return Scanner(ScanConfig.from_dict(config)).scan(path)
