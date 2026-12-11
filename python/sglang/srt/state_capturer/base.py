import dataclasses
import gc
import logging
import mmap
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.pool_host.common import (
    ALLOC_MEMORY_FUNCS,
    HostTensorAllocator,
    _cuda_host_unregister,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.utils import is_cuda, is_hip

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()

_GB = 1024 * 1024 * 1024
_MB = 1024 * 1024
# Small pageable host caches (e.g. unit tests) are eagerly filled so raw
# `host_cache.buffer` inspection sees `fill_value` immediately; multi-GB
# production KV pools avoid faulting hundreds of GB of anonymous pages upfront
# and instead materialize `fill_value` lazily on unwritten slots.
_PAGEABLE_EAGER_FILL_MAX_BYTES = 256 * _MB


def get_tensor_size_bytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class BaseDeviceCache:
    def __init__(
        self,
        max_batch_size: int,
        num_layers: int,
        topk_size: int,
        device: str,
        name: str,
        fill_value: int = 0,
    ):
        self.fill_value = int(fill_value)
        self.buffer = torch.full(
            (max_batch_size, num_layers, topk_size),
            self.fill_value,
            dtype=torch.int32,
            device=device,
        )
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._log_allocation()

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        batch = topk_indices.shape[0]
        self.buffer[:batch, layer_id, :] = topk_indices

    def get_buffer_size_bytes(self):
        return get_tensor_size_bytes(self.buffer)

    def _log_allocation(self):
        size_mb = self.get_buffer_size_bytes() / _MB
        logger.info(
            f"DeviceCache[{self.name}] allocated: shape={tuple(self.buffer.shape)}, "
            f"size={size_mb:.2f} MB"
        )


class BaseHostCache:
    def __init__(
        self,
        num_tokens: int,
        num_layers: int,
        topk_size: int,
        name: str,
        device: str,
        fill_value: int = 0,
    ):
        shape = (num_tokens, num_layers, topk_size)
        size_bytes = num_tokens * num_layers * topk_size * 4
        self.fill_value = int(fill_value)
        self._mmap_obj: Optional[mmap.mmap] = None
        self._valid_slots: Optional[torch.Tensor] = (
            torch.zeros(num_tokens, dtype=torch.bool)
            if self.fill_value != 0
            else None
        )
        self._lazy_zero_pages = False

        # Indexer selections arrive in CPU staging tensors. The final scatter
        # needs ordinary host memory, even when the staging transfer uses DMA.
        # Map demand-paged anonymous memory for the full virtual KV address space.
        self.pageable = name == "indexer_topk" and bool(
            envs.SGLANG_INDEXER_REPLAY_DIR.get()
        )
        self._pinned = False
        if self.pageable:
            self._mmap_obj = mmap.mmap(-1, max(1, size_bytes))
            self.buffer = torch.frombuffer(
                self._mmap_obj, dtype=torch.int32, count=num_tokens * num_layers * topk_size
            ).view(shape)
            if self.fill_value != 0:
                if size_bytes <= _PAGEABLE_EAGER_FILL_MAX_BYTES:
                    self.buffer.fill_(self.fill_value)
                else:
                    self._lazy_zero_pages = True
        else:
            alloc = ALLOC_MEMORY_FUNCS[device]
            self._pinned = str(device) != "cpu" and (_is_cuda or _is_hip)
            self.buffer = alloc(
                shape,
                dtype=torch.int32,
                device="cpu",
                pin_memory=self._pinned,
                allocator=HostTensorAllocator(),
            )
            self.buffer.fill_(self.fill_value)
        self.num_tokens = num_tokens
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.name = name
        self._log_allocation()

    def write(self, slots: torch.Tensor, values: torch.Tensor) -> None:
        if self.buffer is None:
            return
        self.buffer[slots] = values
        if self._valid_slots is not None:
            self._valid_slots[slots] = True

    def gather(self, cache_pool_idx: torch.Tensor) -> torch.Tensor:
        if self.buffer is None:
            raise RuntimeError(f"HostCache[{self.name}] has been destroyed")
        out = self.buffer[cache_pool_idx]
        if self._lazy_zero_pages and self._valid_slots is not None and out.numel() > 0:
            unwritten = ~self._valid_slots[cache_pool_idx]
            if unwritten.any():
                out = out.clone()
                out[unwritten] = self.fill_value
        return out

    def release_physical_pages(self) -> None:
        """Return demand-paged anonymous mmap physical pages to the OS on cache flush / sleep."""
        if self.buffer is None:
            return
        if self._valid_slots is not None:
            self._valid_slots.zero_()
        if self.pageable and self._mmap_obj is not None:
            if hasattr(self._mmap_obj, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                self._mmap_obj.madvise(mmap.MADV_DONTNEED)
            self._lazy_zero_pages = self.fill_value != 0
        else:
            self.buffer.fill_(self.fill_value)

    def destroy(self):
        if self.buffer is None and self._mmap_obj is None:
            return
        if self.buffer is not None and self._pinned:
            _cuda_host_unregister(self.buffer)
            self._pinned = False
        self.buffer = None
        self._valid_slots = None
        if self._mmap_obj is not None:
            mmap_obj = self._mmap_obj
            self._mmap_obj = None
            try:
                if hasattr(mmap_obj, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                    mmap_obj.madvise(mmap.MADV_DONTNEED)
                mmap_obj.close()
            except BufferError:
                gc.collect()
                mmap_obj.close()

    def get_buffer_size_bytes(self):
        return get_tensor_size_bytes(self.buffer)

    def _log_allocation(self):
        size_gb = self.get_buffer_size_bytes() / _GB
        logger.info(
            f"HostCache[{self.name}] allocated: shape={tuple(self.buffer.shape)}, "
            f"size={size_gb:.2f} GB"
        )


@dataclasses.dataclass
class TopkCaptureOutput:
    """Holds GPU tensors captured during forward for overlap scheduling.
    map_device_tensors() D2H-copies them before copy_done.record() (may run on
    the dedicated result-copy stream); finalize() runs after copy_done.synchronize().
    """

    out_cache_loc: torch.Tensor
    topk: torch.Tensor
    host_cache: BaseHostCache

    def map_device_tensors(self, fn):
        # Device-tensor fields only; caller injects the copy+safety primitive
        # (see GenerationBatchResult.copy_to_cpu).
        self.out_cache_loc = fn(self.out_cache_loc)
        self.topk = fn(self.topk)

    def finalize(self):
        self.host_cache.write(self.out_cache_loc, self.topk)


class BaseTopkCapturer:
    def __init__(
        self,
        num_tokens: int,
        max_batch_size: int,
        num_layers: int,
        topk_size: int,
        device: str,
        name: str,
        device_topk_size: Optional[int] = None,
        fill_value: int = 0,
    ):
        """device_topk_size defaults to topk_size; pass a different value when
        the device buffer needs extra columns (e.g. fused shared experts) that
        are dropped before writing to host_cache via [:topk_size] truncation.
        """
        self.num_layers = num_layers
        self.topk_size = topk_size
        self.fill_value = int(fill_value)

        self.host_cache = BaseHostCache(
            num_tokens,
            num_layers,
            topk_size,
            name=name,
            device=device,
            fill_value=self.fill_value,
        )
        self.device_cache = BaseDeviceCache(
            max_batch_size,
            num_layers,
            device_topk_size if device_topk_size is not None else topk_size,
            device,
            name=name,
            fill_value=self.fill_value,
        )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        self.device_cache.capture(layer_id, topk_indices)

    def release_physical_pages(self) -> None:
        self.host_cache.release_physical_pages()

    def destroy(self):
        self.host_cache.destroy()

    def _get_local_slice(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
    ) -> torch.Tensor:
        """Return the device_cache slice for this forward batch, GPU-resident.

        Default assumes per-rank-local capture: each rank writes [:local_num_tokens)
        to its own device_cache. Subclasses with global-tensor capture semantics
        (e.g. shared cuda graph buffer indexed by dp_rank) should override and
        consume can_run_graph / cuda_graph_batch.
        """
        del can_run_graph, cuda_graph_batch  # reserved for subclass override
        num_tokens = forward_batch.out_cache_loc.shape[0]
        return self.device_cache.buffer[:num_tokens, :, : self.topk_size]

    @staticmethod
    def gather_slot_indices(
        req_pool_idx: int,
        start_len: int,
        stop_len: int,
        req_to_token_pool: ReqToTokenPool,
    ) -> torch.Tensor:
        """Perform AT MOST ONE D2H transfer for the request's ``[start_len, stop_len)`` slot span."""
        if start_len < 0:
            raise ValueError(f"{start_len=} must be non-negative")
        if stop_len < start_len:
            raise ValueError(
                f"Invalid slot span [{start_len}, {stop_len}): start_len exceeds stop_len"
            )
        if stop_len == start_len:
            return torch.empty((0,), dtype=torch.int32, device="cpu")
        return (
            req_to_token_pool.req_to_token[req_pool_idx, start_len:stop_len]
            .cpu()
            .clone()
        )

    def get_topk(
        self,
        req_pool_idx: int,
        seqlen: int,
        req_to_token_pool: ReqToTokenPool,
        start_len: int = 0,
        end_len: Optional[int] = None,
    ) -> torch.Tensor:
        if start_len < 0:
            raise ValueError(f"{start_len=} must be non-negative")
        if end_len is None:
            stop = max(start_len, seqlen - 1)
        else:
            stop = end_len
            if stop < start_len:
                raise ValueError(
                    f"Invalid capture span [{start_len}, {stop}) for {seqlen=}"
                )
        if stop == start_len:
            return torch.empty(
                (0, self.num_layers, self.topk_size),
                dtype=torch.int32,
                device="cpu",
            )
        cache_pool_idx = self.gather_slot_indices(
            req_pool_idx=req_pool_idx,
            start_len=start_len,
            stop_len=stop,
            req_to_token_pool=req_to_token_pool,
        )
        return self.host_cache.gather(cache_pool_idx)

    def on_forward_end(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
        no_copy_to_cpu: bool = False,
    ) -> Optional[TopkCaptureOutput]:
        """If no_copy_to_cpu is True, return a TopkCaptureOutput holding GPU tensors so
        the overlap thread can do non-blocking D2H + finalize itself. Otherwise sync
        D2H inline and return None (legacy non-overlap path).
        """
        slice_gpu = self._get_local_slice(
            forward_batch, can_run_graph, cuda_graph_batch
        )
        # get_topk reads req_to_token IDs; attention may have rebound the write
        # loc to kernel-facing IDs, which are neither stable nor the same space.
        out_cache_loc = forward_batch.out_cache_loc_virtual
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        else:
            # Kernel batches may be padded; only real request tokens are stored.
            slice_gpu = slice_gpu[: out_cache_loc.shape[0]]
        out_cache_loc = out_cache_loc[: slice_gpu.shape[0]]
        if no_copy_to_cpu:
            # Clone before the next overlapping forward reuses these buffers.
            return TopkCaptureOutput(
                out_cache_loc=out_cache_loc.clone(),
                topk=slice_gpu.clone(),
                host_cache=self.host_cache,
            )
        out_cache_loc_cpu = out_cache_loc.cpu()
        self.host_cache.write(out_cache_loc_cpu, slice_gpu.cpu())
        return None
