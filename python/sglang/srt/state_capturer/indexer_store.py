"""Store request-local indexer selections in independently decompressible row blocks."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import threading
from typing import Any, Dict, Optional
import uuid

import numpy as np
import zstandard

from sglang.srt.environ import envs

_EXECUTOR_LOCK = threading.Lock()
_EXECUTOR_CACHE: tuple[int, Optional[ThreadPoolExecutor]] = (0, None)
_THREAD_LOCAL = threading.local()


def _get_thread_compressor() -> zstandard.ZstdCompressor:
    compressor = getattr(_THREAD_LOCAL, "compressor", None)
    if compressor is None:
        compressor = zstandard.ZstdCompressor(level=1, write_checksum=True)
        _THREAD_LOCAL.compressor = compressor
    return compressor


def _get_writer_executor(num_threads: int) -> Optional[ThreadPoolExecutor]:
    global _EXECUTOR_CACHE
    if num_threads <= 1:
        return None
    with _EXECUTOR_LOCK:
        cached_threads, executor = _EXECUTOR_CACHE
        if executor is None or cached_threads != num_threads:
            if executor is not None:
                executor.shutdown(wait=False)
            executor = ThreadPoolExecutor(
                max_workers=num_threads,
                thread_name_prefix="sglang-indexer-zstd",
            )
            _EXECUTOR_CACHE = (num_threads, executor)
        return executor


def _gather_and_compress_chunk(
    host_cache,
    block_slots,
    expected_rows: int,
    n_layers: int,
    width: int,
) -> bytes:
    rows = host_cache.gather(block_slots)
    data = rows.contiguous().numpy()
    if data.dtype != np.dtype("<i4") or data.shape != (expected_rows, n_layers, width):
        raise ValueError(
            f"Unexpected indexer capture geometry: dtype={data.dtype}, "
            f"shape={data.shape}, expected={(expected_rows, n_layers, width)}"
        )
    return _get_thread_compressor().compress(memoryview(data).cast("B"))


def write_indexer_selection(root, capturer, req_pool_idx, pool, start, stop):
    if start < 0 or stop < start:
        raise ValueError(f"Invalid indexer selection span [{start}, {stop})")
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    key = uuid.uuid4().hex
    temporary = root / (key + ".partial")
    target = root / key
    offsets = [0]
    n_layers, width = capturer.num_indexer_layers, capturer.index_topk
    rows_per_block = max(1, (8 << 20) // (4 * width * n_layers))
    total_rows = stop - start

    # Perform AT MOST ONE D2H copy for the entire request's `[start, stop)` slot span
    # instead of invoking `.cpu()` per 8 MiB chunk inside the compression loop.
    cache_pool_idx = capturer.gather_slot_indices(
        req_pool_idx=req_pool_idx,
        start_len=start,
        stop_len=stop,
        req_to_token_pool=pool,
    )
    chunk_spans = [
        (rel_lo, min(total_rows, rel_lo + rows_per_block))
        for rel_lo in range(0, total_rows, rows_per_block)
    ]
    writer_threads = max(1, int(envs.SGLANG_INDEXER_WRITER_THREADS.get() or 1))
    executor = (
        _get_writer_executor(writer_threads) if len(chunk_spans) > 1 else None
    )

    try:
        with temporary.open("xb") as output:
            if executor is None:
                for rel_lo, rel_hi in chunk_spans:
                    compressed = _gather_and_compress_chunk(
                        capturer.host_cache,
                        cache_pool_idx[rel_lo:rel_hi],
                        rel_hi - rel_lo,
                        n_layers,
                        width,
                    )
                    output.write(compressed)
                    offsets.append(output.tell())
            else:
                max_inflight = max(2, writer_threads * 2)
                pending = deque()
                span_iter = iter(chunk_spans)

                for _ in range(min(max_inflight, len(chunk_spans))):
                    rel_lo, rel_hi = next(span_iter)
                    pending.append(
                        executor.submit(
                            _gather_and_compress_chunk,
                            capturer.host_cache,
                            cache_pool_idx[rel_lo:rel_hi],
                            rel_hi - rel_lo,
                            n_layers,
                            width,
                        )
                    )

                while pending:
                    compressed = pending.popleft().result()
                    output.write(compressed)
                    offsets.append(output.tell())
                    try:
                        rel_lo, rel_hi = next(span_iter)
                    except StopIteration:
                        continue
                    pending.append(
                        executor.submit(
                            _gather_and_compress_chunk,
                            capturer.host_cache,
                            cache_pool_idx[rel_lo:rel_hi],
                            rel_hi - rel_lo,
                            n_layers,
                            width,
                        )
                    )
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(
        format="indexer-zstd-v1",
        key=key,
        start=start,
        rows=total_rows,
        layers=n_layers,
        width=width,
        block_rows=rows_per_block,
        offsets=offsets,
    )


def read_indexer_selection(root, manifest: Dict[str, Any]) -> np.ndarray:
    """Read and decompress an ``indexer-zstd-v1`` block-compressed selection file."""
    if manifest.get("format") != "indexer-zstd-v1":
        raise ValueError(f"Unsupported indexer manifest format: {manifest.get('format')!r}")
    rows = int(manifest["rows"])
    n_layers = int(manifest["layers"])
    width = int(manifest["width"])
    block_rows = int(manifest["block_rows"])
    offsets = list(manifest["offsets"])
    path = Path(root) / manifest["key"]

    out = np.empty((rows, n_layers, width), dtype=np.dtype("<i4"))
    if rows == 0:
        return out
    decompressor = zstandard.ZstdDecompressor()
    num_blocks = len(offsets) - 1
    row_cursor = 0
    with path.open("rb") as f:
        for block_idx in range(num_blocks):
            lo_byte, hi_byte = int(offsets[block_idx]), int(offsets[block_idx + 1])
            f.seek(lo_byte)
            raw_bytes = decompressor.decompress(f.read(hi_byte - lo_byte))
            expected_rows = min(block_rows, rows - row_cursor)
            block_arr = np.frombuffer(raw_bytes, dtype=np.dtype("<i4")).reshape(
                (expected_rows, n_layers, width)
            )
            out[row_cursor : row_cursor + expected_rows] = block_arr
            row_cursor += expected_rows
    if row_cursor != rows:
        raise ValueError(f"Decoded {row_cursor} rows, expected {rows}")
    return out
