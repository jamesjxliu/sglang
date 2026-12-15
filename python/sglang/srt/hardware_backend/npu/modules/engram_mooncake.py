"""Ascend Engram reader backed by Mooncake MemoryEngine."""

import atexit
import logging
from functools import lru_cache

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE

logger = logging.getLogger(__name__)


def _resolve_transport(executor):
    """Resolve the MemoryEngine transport after the worker selects its NPU."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35

    if is_npu_arch35():
        expected, transport = "aicpu", "device_urma"
    elif is_npu_arch22():
        # A2 and A3 share arch 22. Use the same A2 range as Engram host_uva.
        if 220 <= torch.npu.get_soc_version() < 230:
            expected, transport = "aicpu", "device_rdma"
        else:
            expected, transport = "mte", "device_sdma"
    else:
        raise ValueError("Mooncake EngramStore requires Ascend A2, A3 or A5")
    if executor != expected:
        raise ValueError(
            f"Mooncake EngramStore requires pool.executor='{expected}' on this NPU"
        )
    return transport


@lru_cache(maxsize=1)
def _open_store(pool, layers, dim, device):
    transport = _resolve_transport(pool.executor)
    from mooncake.engram import EngramStore, EngramStoreConfig

    store = EngramStore(
        tables={
            str(layer): {"num_rows": count, "row_bytes": dim} for layer, count in layers
        },
        config=EngramStoreConfig(
            backend="memfabric",
            memory_engine_config={
                "server_url": pool.store_url,
                "transport": transport,
                "owner_endpoints": [pool.owner_endpoint],
                "world_size": pool.world_size,
                "host_mem_max_gib": pool.host_mem_max_gib,
            },
            timeout=pool.timeout_seconds,
            group_size=1,
            max_lookup_rows=1048576,
        ),
    )
    atexit.register(store.close)
    logger.info("EngramStore joined MemoryEngine on NPU %s via %s", device, transport)
    return store, transport


class MooncakeEngramBackend:
    def __init__(self, layout, dim, layer_id, storage, pool):
        if storage is None:
            raise ValueError("Mooncake EngramStore requires INT8 codes")
        self.name = str(layer_id)
        self.dim = dim
        self.rows = layout.num_embeddings[layout.layer_ids.index(layer_id)]
        self.dtype = torch.int8
        self.store, self.protocol = _open_store(
            pool,
            tuple(zip(layout.layer_ids, layout.num_embeddings)),
            dim,
            torch.npu.current_device(),
        )
        self.ready = False
        self.weight_checked = False
        self.scale_loaded = False
        self.logged_lookup = False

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

    def gather(self, indices, out=None):
        if not self.ready:
            raise RuntimeError("Engram scales are not ready")
        if out is None:
            out = torch.empty(
                (*indices.shape, self.dim), device=indices.device, dtype=torch.bfloat16
            )
        if not indices.numel():
            return out
        self.store.lookup_device(
            self.name,
            indices,
            out,
            scales=self.scale.view(torch.uint8),
            allow_graph=self.protocol == "device_sdma",
        )
        if not self.logged_lookup:
            logger.info(
                "EngramStore.lookup_device protocol=%s layer=%s rows=%d",
                self.protocol,
                self.name,
                indices.numel(),
            )
            self.logged_lookup = True
        return out


class MooncakeDecodeInputs:
    """Stage standalone BM reads into per-graph BF16 inputs before replay."""

    def __init__(self, model, batch, capture):
        # Hashing updates request history. Capture it once, independently of
        # the model, so the host can read fresh IDs before BatchCopy.
        batch.engram_decode_inputs = None
        self.hash_graph = torch.npu.NPUGraph()
        with capture(self.hash_graph):
            self.ids = model.engram_hasher(batch.input_ids, batch)
        layers = model.engram_layout.layer_ids
        readers = [model.layers[i].engram.embed._offload_backend for i in layers]
        self.store = readers[0].store
        self.names = tuple(reader.name for reader in readers)
        self.scales = tuple(reader.scale.view(torch.uint8) for reader in readers)
        shape = (self.ids.size(0), self.ids.size(2))
        self.outputs = tuple(
            torch.zeros(
                (*shape, reader.dim),
                dtype=torch.bfloat16,
                device=batch.input_ids.device,
            )
            for reader in readers
        )
        batch.engram_decode_inputs = self

    def refresh(self):
        self.hash_graph.replay()
        self.store.lookup_device(self.names, self.ids, self.outputs, scales=self.scales)
