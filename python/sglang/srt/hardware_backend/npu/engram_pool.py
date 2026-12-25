"""NPU Engram pool settings used during argument resolution and graph capture."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.arg_groups.engram_config import EngramPoolConfig


def resolve_external_pool(pool: EngramPoolConfig, raw: dict) -> EngramPoolConfig:
    """Only the standalone owner contributes DRAM. SGLang workers are readers."""
    if pool.backend != "mooncake":
        raise ValueError("--engram-config: pool.backend must be 'native' or 'mooncake'")
    if "contribute" in raw:
        raise ValueError("--engram-config: only native pools take contribute")
    if not pool.owner_endpoint or pool.world_size < 2 or pool.host_mem_max_gib < 1:
        raise ValueError(
            "--engram-config: mooncake needs owner_endpoint, "
            "world_size >= 2 and host_mem_max_gib >= 1"
        )
    return replace(pool, contribute=False)


def needs_row_staging(pool: EngramPoolConfig | None) -> bool:
    """RDMA and URMA require a host BatchCopy before model graph replay."""
    return pool is not None and pool.backend == "mooncake" and pool.executor == "aicpu"
