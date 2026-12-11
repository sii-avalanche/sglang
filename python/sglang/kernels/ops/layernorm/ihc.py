"""Generic 2-alpha Identity Hyper-Connection (iHC) Triton kernels (used by N266 / DeepSeek-V4 iHC)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.hy4_ihc import (
    _hy4_ihc_pre_stage1,
    _hy4_ihc_pre_stage2,
    fused_hy4_ihc_post as fused_ihc_post,
)


@triton.jit
def _n266_ihc_pre_tiled_stage1(
    x_ptr,
    fn_ptr,
    part_ptr,
    T,
    K_TOTAL: tl.constexpr,
    TWO_HC: tl.constexpr,
    NSPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PART_STRIDE: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1)
    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = row_offs < T
    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < TWO_HC

    num_k_blocks = tl.cdiv(K_TOTAL, BLOCK_K)
    blocks_per_split = tl.cdiv(num_k_blocks, NSPLIT)
    first_kb = pid_s * blocks_per_split
    last_kb = tl.minimum(first_kb + blocks_per_split, num_k_blocks)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sumsq = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for kb in range(first_kb, last_kb):
        k_offs = kb * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_TOTAL
        x_tile = tl.load(
            x_ptr + row_offs[:, None] * K_TOTAL + k_offs[None, :],
            mask=row_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_tile = tl.load(
            fn_ptr + n_offs[:, None] * K_TOTAL + k_offs[None, :],
            mask=n_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc, input_precision="ieee")
        sumsq += tl.sum(x_tile * x_tile, axis=1)

    base = part_ptr + (row_offs * NSPLIT + pid_s) * PART_STRIDE
    tl.store(base, sumsq, mask=row_mask)
    tl.store(
        base[:, None] + 1 + n_offs[None, :],
        acc,
        mask=row_mask[:, None] & n_mask[None, :],
    )


def fused_n266_ihc_pre(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    magnitude: float,
    norm_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2-alpha N266 identity hyper-connection pre-mix (`post` has no `+ hc_eps`)."""
    x = x.contiguous()
    hc_fn = hc_fn.float().contiguous()
    hc_scale = hc_scale.float().contiguous()
    hc_base = hc_base.float().contiguous()
    T, hc_mult, hidden_size = x.shape
    k_total = hc_mult * hidden_size

    if T == 0:
        return (
            torch.empty((0, hidden_size), dtype=x.dtype, device=x.device),
            torch.empty((0, hc_mult), dtype=torch.float32, device=x.device),
        )

    y = torch.empty((T, hidden_size), dtype=x.dtype, device=x.device)
    post = torch.empty((T, hc_mult), dtype=torch.float32, device=x.device)
    BLOCK_D = 1024
    hc_pow2 = triton.next_power_of_2(hc_mult)
    part_stride = 1 + 2 * hc_pow2

    if T <= 64 or hc_pow2 != hc_mult or 2 * hc_mult > 16:
        BLOCK_K = 1024
        nsplit = triton.cdiv(k_total, BLOCK_K)
        part = torch.empty((T, nsplit, part_stride), dtype=torch.float32, device=x.device)
        _hy4_ihc_pre_stage1[(T, nsplit)](
            x,
            hc_fn,
            part,
            K_TOTAL=k_total,
            HC_MULT=hc_mult,
            HC_POW2=hc_pow2,
            NSPLIT=nsplit,
            BLOCK_K=BLOCK_K,
            PART_STRIDE=part_stride,
            num_warps=8,
            enable_fp_fusion=False,
        )
    else:
        BLOCK_M = 64
        BLOCK_N = 16
        BLOCK_K = 256
        nsplit = 8
        part = torch.empty((T, nsplit, part_stride), dtype=torch.float32, device=x.device)
        _n266_ihc_pre_tiled_stage1[(triton.cdiv(T, BLOCK_M), nsplit)](
            x,
            hc_fn,
            part,
            T,
            K_TOTAL=k_total,
            TWO_HC=2 * hc_mult,
            NSPLIT=nsplit,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_K=BLOCK_K,
            PART_STRIDE=part_stride,
            num_warps=4,
            enable_fp_fusion=False,
        )

    _hy4_ihc_pre_stage2[(T, triton.cdiv(hidden_size, BLOCK_D))](
        x,
        part,
        hc_scale,
        hc_base,
        y,
        post,
        hidden_size=hidden_size,
        K_TOTAL=k_total,
        HC_MULT=hc_mult,
        HC_POW2=hc_pow2,
        NSPLIT=nsplit,
        PART_STRIDE=part_stride,
        BLOCK_D=BLOCK_D,
        magnitude=magnitude,
        norm_eps=norm_eps,
        hc_eps=hc_eps,
        post_eps=0.0,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y, post


__all__ = ["fused_ihc_post", "fused_n266_ihc_pre"]
