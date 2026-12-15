"""Eager Ascend 950 Engram reader backed by Mooncake MemoryEngine."""

import atexit
import logging
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.layers.engram import _e8m0_to_float

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _open_store(root, namespace, layers, dim, device):
    from mooncake.engram import EngramStore, EngramStoreConfig

    store = EngramStore(
        tables={
            str(layer): {"num_rows": count, "row_bytes": dim} for layer, count in layers
        },
        namespace=namespace,
        config=EngramStoreConfig(
            backend="memfabric_host",
            memory_engine_config=str(Path(root) / "model.json"),
            manifest_dir=root,
            group_size=1,
            max_lookup_rows=1048576,
        ),
    )
    atexit.register(store.close)
    logger.info("EngramStore joined MemoryEngine on NPU %s", device)
    return store


class MooncakeEngramBackend:
    def __init__(self, layout, dim, layer_id, storage=None):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        if not is_npu_arch35() or storage is None:
            raise ValueError(
                "This EngramStore reader requires Ascend A5 and INT8 codes"
            )
        self.name = str(layer_id)
        self.dim = dim
        self.rows = layout.num_embeddings[layout.layer_ids.index(layer_id)]
        self.dtype = torch.int8
        self.store = _open_store(
            os.environ["ENGRAM_ME_DIR"],
            os.environ["ENGRAM_NAMESPACE"],
            tuple(zip(layout.layer_ids, layout.num_embeddings)),
            dim,
            torch.npu.current_device(),
        )
        self.ready = False
        self.weight_checked = False
        self.scale_loaded = False
        self.calls = 0
        self.direct = os.getenv("ENGRAM_ME_DIRECT", "0") == "1"
        self.fused = self.direct and os.getenv("ENGRAM_ME_FUSED", "0") == "1"
        self.allow_graph = self.direct and os.getenv("ENGRAM_ME_GRAPH", "0") == "1"
        self.prefetch_enabled = (
            self.fused and os.getenv("ENGRAM_ME_PREFETCH", "0") == "1"
        )
        self.operation = (
            "lookup_device_fused"
            if self.fused
            else "lookup_device"
            if self.direct
            else "lookup"
        )

    def install_params(self, embed):
        embed._derived_weight_cache_error = (
            "Restart the DRAM owner to update Engram weights"
        )
        embed.rows = self.rows
        embed.row_start = 0
        embed.weight = nn.Parameter(
            torch.empty(self.rows, self.dim, device="meta", dtype=self.dtype),
            requires_grad=False,
        )
        embed.weight.weight_loader = self._validate_weight
        embed.scale = nn.Parameter(
            torch.empty(
                self.rows, self.dim // FP8_BLOCK_SIZE, dtype=torch.float8_e8m0fnu
            ),
            requires_grad=False,
        )
        embed.scale.weight_loader = self._load_scale
        self.scale = embed.scale

    def _validate_weight(self, param, loaded_weight):
        if (
            self.ready
            or loaded_weight.shape != param.shape
            or loaded_weight.dtype != self.dtype
        ):
            raise ValueError(f"Unexpected Engram weight for layer {self.name}")

        self.weight_checked = True

    def _load_scale(self, param, loaded_weight):
        if (
            self.ready
            or loaded_weight.shape != param.shape
            or loaded_weight.dtype not in (torch.uint8, torch.float8_e8m0fnu)
        ):
            raise ValueError(f"Unexpected Engram scale for layer {self.name}")
        param.data.view(torch.uint8).copy_(loaded_weight.view(torch.uint8))
        self.scale_loaded = True

    def finish_load(self, label):
        if not (self.scale_loaded and self.weight_checked):
            raise RuntimeError(f"Missing Engram weight or scales for {label}")
        self.ready = True

    def gather(self, indices):
        if not self.ready:
            raise RuntimeError("Engram scales are not ready")
        if indices.numel() == 0:
            return torch.empty(
                (*indices.shape, self.dim), device=indices.device, dtype=torch.bfloat16
            )
        codes = torch.empty(
            (*indices.shape, self.dim),
            device=indices.device,
            dtype=torch.bfloat16 if self.fused else torch.uint8,
        )
        if self.fused:
            self.store.lookup_device(
                self.name,
                indices,
                codes,
                scales=self.scale.view(torch.uint8),
                allow_graph=self.allow_graph,
            )
        elif self.direct:
            self.store.lookup_device(
                self.name, indices, codes, allow_graph=self.allow_graph
            )
        else:
            self.store.lookup([self.name] * indices.size(1), indices, codes)
        if self.allow_graph and torch.npu.is_current_stream_capturing():
            logger.info(
                "EngramStore captured layer=%s shape=%s",
                self.name,
                tuple(indices.shape),
            )
        self.calls += 1
        if self.calls <= 3 or self.calls % 16 == 0:
            logger.info(
                "EngramStore.%s layer=%s rows=%d calls=%d",
                self.operation,
                self.name,
                indices.numel(),
                self.calls,
            )
        if self.fused:
            return codes
        rows = codes.view(self.dtype).float().unflatten(-1, (-1, FP8_BLOCK_SIZE))
        scales = _e8m0_to_float(self.scale.view(torch.uint8)[indices]).unsqueeze(-1)
        return (rows * scales).flatten(-2).to(torch.bfloat16)
