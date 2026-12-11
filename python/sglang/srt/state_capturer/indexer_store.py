"""Store request-local indexer selections in independently decompressible row blocks."""
import os
import uuid
from pathlib import Path

import numpy as np
import zstandard


def write_indexer_selection(root, capturer, req_pool_idx, pool, start, stop):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    key = uuid.uuid4().hex
    temporary = root / (key + ".partial")
    target = root / key
    offsets = [0]
    n_layers, width = capturer.num_indexer_layers, capturer.index_topk
    rows_per_block = max(1, (8 << 20) // (4 * width * n_layers))
    compressor = zstandard.ZstdCompressor(level=1, write_checksum=True)
    try:
        with temporary.open("xb") as output:
            for lo in range(start, stop, rows_per_block):
                hi = min(stop, lo + rows_per_block)
                rows = capturer.get_topk(req_pool_idx, hi + 1, pool, start_len=lo)
                data = rows.contiguous().numpy()
                if data.dtype != np.dtype("<i4") or data.shape != (hi-lo, n_layers, width):
                    raise ValueError("Unexpected indexer capture geometry")
                output.write(compressor.compress(memoryview(data).cast("B")))
                offsets.append(output.tell())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(format="indexer-zstd-v1", key=key, start=start, rows=stop-start,
                layers=n_layers, width=width, block_rows=rows_per_block, offsets=offsets)
