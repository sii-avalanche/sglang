import logging
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_num_indexer_layers,
    is_deepseek_v4,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_resources,
    get_schedule,
    get_spec,
)
from sglang.srt.state_capturer.base import BaseTopkCapturer

logger = logging.getLogger(__name__)


def _compute_indexer_capturer_max_batch_size(
    *,
    max_running_requests: int,
    num_tokens: int,
    model_config: Optional[ModelConfig] = None,
) -> int:
    """Compute a per-rank device capture buffer height covering chunked/unchunked
    prefill, MIXED batches, speculative TARGET_VERIFY, and CUDA Graph buckets.
    """
    sched = get_schedule()
    chunked = getattr(sched, "chunked_prefill_size", None)
    max_prefill = int(getattr(sched, "max_prefill_tokens", None) or 0)
    context_len = int(getattr(model_config, "context_len", None) or 0)
    if context_len <= 0:
        try:
            context_len = int(getattr(get_model(), "context_len", None) or 0)
        except Exception:
            context_len = 0

    if chunked is not None and int(chunked) > 0:
        prefill_budget = max(int(chunked), max_prefill)
    else:
        unbounded = max(max_prefill, context_len, int(max_running_requests))
        prefill_budget = (
            min(unbounded, int(num_tokens)) if int(num_tokens) > 0 else unbounded
        )
        prefill_budget = max(prefill_budget, max_prefill)

    cg_decode_max = int(getattr(sched, "cuda_graph_max_bs", None) or 0)
    cg_prefill_max = 0
    try:
        exec_ctx = get_exec()
        cg_decode_max = max(
            cg_decode_max, int(getattr(exec_ctx, "cuda_graph_max_bs", None) or 0)
        )
        exec_cg = getattr(exec_ctx, "graph", None) or getattr(
            exec_ctx, "cuda_graph", None
        )
        if exec_cg is not None:
            cg_decode_max = max(
                cg_decode_max,
                int(getattr(exec_cg, "cuda_graph_max_bs_decode", None) or 0),
            )
            cg_prefill_max = max(
                cg_prefill_max,
                int(getattr(exec_cg, "cuda_graph_max_bs_prefill", None) or 0),
            )
            cg_decode_list = getattr(exec_cg, "cuda_graph_bs_decode", None) or ()
            if cg_decode_list:
                cg_decode_max = max(
                    cg_decode_max, max(int(x) for x in cg_decode_list)
                )
            cg_prefill_list = getattr(exec_cg, "cuda_graph_bs_prefill", None) or ()
            if cg_prefill_list:
                cg_prefill_max = max(
                    cg_prefill_max, max(int(x) for x in cg_prefill_list)
                )
            cg_cfg = getattr(exec_cg, "cuda_graph_config", None)
            if cg_cfg is not None:
                for phase_key, is_prefill in (("decode", False), ("prefill", True)):
                    phase_cfg = (
                        cg_cfg.get(phase_key)
                        if isinstance(cg_cfg, dict)
                        else getattr(cg_cfg, phase_key, None)
                    )
                    if phase_cfg is not None:
                        p_max = int(getattr(phase_cfg, "max_bs", None) or 0)
                        p_bs = getattr(phase_cfg, "bs", None) or ()
                        if p_bs:
                            p_max = max(p_max, max(int(x) for x in p_bs))
                        if is_prefill:
                            cg_prefill_max = max(cg_prefill_max, p_max)
                        else:
                            cg_decode_max = max(cg_decode_max, p_max)
    except Exception:
        pass

    decode_bs = max(int(max_running_requests), cg_decode_max)
    prefill_budget = max(prefill_budget, cg_prefill_max)

    try:
        draft_tokens = int(
            getattr(get_spec(), "speculative_num_draft_tokens", None) or 0
        )
    except Exception:
        draft_tokens = 0
    verify_width = max(1, draft_tokens)
    spec_verify_budget = decode_bs * verify_width
    mixed_budget = prefill_budget + decode_bs

    return max(1, prefill_budget, mixed_budget, decode_bs, spec_verify_budget)


class IndexerTopkCapturer(BaseTopkCapturer):
    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
        model_config: Optional[ModelConfig] = None,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk

        # DP-attention capture is per-rank-local: each rank writes [:local_batch, ...]
        # to its own device_cache, so the buffer only needs to fit one rank's batch.
        max_batch_size = _compute_indexer_capturer_max_batch_size(
            max_running_requests=max_running_requests,
            num_tokens=num_tokens,
            model_config=model_config,
        )

        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            fill_value=-1,
        )


def get_global_indexer_capturer() -> Optional[IndexerTopkCapturer]:

    return get_resources().indexer_capturer


def set_global_indexer_capturer(capturer: Optional[IndexerTopkCapturer]):

    get_resources().indexer_capturer = capturer


def destroy_global_indexer_capturer():
    if (capturer := get_resources().indexer_capturer) is not None:
        capturer.destroy()
    get_resources().indexer_capturer = None


def maybe_capture_indexer_topk(
    layer_id: int, topk_indices: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Capture topk for layer_id if a capturer is set; pass through unchanged.

    Works in both expression context (`return maybe_capture_indexer_topk(...)`)
    and statement context (call for side-effect, ignore return).
    """
    if topk_indices is None:
        return None
    if (cap := get_global_indexer_capturer()) is not None:
        cap.capture(layer_id=layer_id, topk_indices=topk_indices)
    return topk_indices


def extract_indexer_topk_from_meta_info(
    data: dict,
    *,
    replay_dir: Optional[Union[str, Path]] = None,
    resolve_manifest: bool = True,
):
    """Extract ``indexer_topk`` from response ``meta_info``.

    Supports:
    - ``bytes`` / ``bytearray`` / ``memoryview`` (binary msgpack wire format),
    - ``str`` (base64-encoded int32 bytes),
    - ``dict`` (``indexer-zstd-v1`` block-compressed manifest; decompressed to
      flat ``np.int32`` when ``resolve_manifest=True`` and ``replay_dir`` or
      ``SGLANG_INDEXER_REPLAY_DIR`` contains the referenced file, otherwise
      returned as the manifest ``dict``).
    """
    raw = data["meta_info"].get("indexer_topk", None)
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray, memoryview)):
        return np.frombuffer(raw, dtype=np.int32)
    if isinstance(raw, str):
        return np.frombuffer(
            pybase64.b64decode(raw.encode("utf-8")), dtype=np.int32
        )
    if isinstance(raw, dict):
        if raw.get("format") != "indexer-zstd-v1":
            raise ValueError(
                f"Unsupported indexer_topk manifest format: {raw.get('format')!r}"
            )
        if resolve_manifest:
            root = replay_dir or raw.get("root") or envs.SGLANG_INDEXER_REPLAY_DIR.get()
            if root and (Path(root) / raw["key"]).is_file():
                from sglang.srt.state_capturer.indexer_store import (
                    read_indexer_selection,
                )

                return read_indexer_selection(root, raw).reshape(-1)
        return dict(raw)
    raise TypeError(f"Unsupported meta_info['indexer_topk'] type: {type(raw)!r}")


def create_indexer_capturer(
    *,
    model_config: ModelConfig,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:

    enable = get_exec().features.enable_return_indexer_topk
    # Producer wiring is CUDA/NPU-only; other backends
    # would create a capturer but never feed it.
    if enable and device != "cuda" and device != "npu":
        logger.warning(
            "indexer-topk capture is not wired for %s backend. Disabling capturer.",
            device,
        )
        return None

    hf_text_config = model_config.hf_text_config
    if enable:
        if get_parallel().attn_cp_size != 1 or is_dsa_enable_prefill_cp():
            raise ValueError(
                "IndexerTopkCapturer does not support attention context parallelism "
                "(attn_cp_size != 1 or dsa_enable_prefill_cp)"
            )
        if get_parallel().attn_tp_size > 1:
            # DSv4 C4 computes request-local picks for all local queries on each TP rank.
            if not is_deepseek_v4(hf_text_config):
                raise ValueError(
                    "TP indexer capture requires replicated DSv4 C4 indices"
                )
            if get_parallel().attn_tp_rank != 0:
                return None
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
        model_config=model_config,
    )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
    model_config: Optional[ModelConfig] = None,
) -> Optional[IndexerTopkCapturer]:
    if not enable:
        return None
    if num_indexer_layers <= 0:
        logger.warning("No indexer layers found, IndexerTopkCapturer disabled")
        return None
    if index_topk <= 0:
        logger.warning(
            "Invalid index_topk=%s, IndexerTopkCapturer disabled", index_topk
        )
        return None
    return IndexerTopkCapturer(
        num_tokens=num_tokens,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        max_running_requests=max_running_requests,
        device=device,
        model_config=model_config,
    )
