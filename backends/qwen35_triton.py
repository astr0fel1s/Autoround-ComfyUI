"""Native Triton kernels for Qwen3.5 GatedDeltaNet and Causal Conv1d on ROCm/CUDA.

Replaces HuggingFace's pure-PyTorch ``torch_chunk_gated_delta_rule``,
``torch_recurrent_gated_delta_rule``, ``causal_conv1d_fn``, and ``causal_conv1d_update``
fallbacks when ``flash-linear-attention`` / ``causal-conv1d`` are not installed.
"""

from __future__ import annotations

import os
import torch
import triton
import triton.language as tl

_AUTOROUND_FUSED_OPS = os.environ.get("AUTOROUND_FUSED_OPS", "1") != "0"

_ORIG_FUNCS: dict[str, object] = {}
_HOOKED = False


@triton.jit
def _causal_conv1d_fwd_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    BD,
    D,
    L,
    stride_x_bd,
    stride_x_l,
    stride_w_d,
    stride_w_k,
    stride_o_bd,
    stride_o_l,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    K_SIZE: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    pid_bd = tl.program_id(0)
    pid_l = tl.program_id(1)
    d = pid_bd % D

    offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
    l_mask = offs_l < L

    acc = tl.zeros((BLOCK_L,), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + d).to(tl.float32)

    x_row = x_ptr + pid_bd * stride_x_bd
    w_row = w_ptr + d * stride_w_d
    for j in tl.static_range(K_SIZE):
        t_idx = offs_l - (K_SIZE - 1 - j)
        valid = l_mask & (t_idx >= 0)
        x_val = tl.load(x_row + t_idx * stride_x_l, mask=valid, other=0.0).to(tl.float32)
        w_val = tl.load(w_row + j * stride_w_k).to(tl.float32)
        acc += x_val * w_val

    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + pid_bd * stride_o_bd + offs_l * stride_o_l, acc.to(out_ptr.dtype.element_ty), mask=l_mask)


@triton.jit
def _causal_conv1d_update_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    bias_ptr,
    out_ptr,
    BD,
    D,
    S,
    stride_x_bd,
    stride_s_bd,
    stride_s_t,
    stride_w_d,
    stride_w_k,
    stride_o_bd,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    K_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < BD
    d = offs % D

    x_val = tl.load(x_ptr + offs * stride_x_bd, mask=mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + d, mask=mask, other=0.0).to(tl.float32)

    # Shift conv_state left by 1 and insert x_val at S - 1, then dot with last K_SIZE taps.
    # For S == K_SIZE (4 in Qwen3.5), tap j uses old state[j + 1] for j < S - 1 and x_val for j == S - 1.
    shift_offset = S - K_SIZE
    for t in tl.static_range(K_SIZE):
        if t < K_SIZE - 1:
            s_val = tl.load(
                state_ptr + offs * stride_s_bd + (shift_offset + t + 1) * stride_s_t,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        else:
            s_val = x_val
        w_val = tl.load(w_ptr + d * stride_w_d + t * stride_w_k, mask=mask, other=0.0).to(tl.float32)
        acc += s_val * w_val
        tl.store(
            state_ptr + offs * stride_s_bd + (shift_offset + t) * stride_s_t,
            s_val.to(state_ptr.dtype.element_ty),
            mask=mask,
        )

    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(out_ptr + offs * stride_o_bd, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _recurrent_gdn_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    g_ptr,
    beta_ptr,
    init_state_ptr,
    out_ptr,
    final_state_ptr,
    B,
    L,
    H_V,
    H_RATIO,
    V_DIM,
    stride_q_b,
    stride_q_l,
    stride_q_h,
    stride_q_k,
    stride_k_b,
    stride_k_l,
    stride_k_h,
    stride_k_k,
    stride_v_b,
    stride_v_l,
    stride_v_h,
    stride_v_v,
    stride_g_b,
    stride_g_l,
    stride_g_h,
    stride_beta_b,
    stride_beta_l,
    stride_beta_h,
    stride_is_b,
    stride_is_h,
    stride_is_k,
    stride_is_v,
    stride_o_b,
    stride_o_l,
    stride_o_h,
    stride_o_v,
    stride_fs_b,
    stride_fs_h,
    stride_fs_k,
    stride_fs_v,
    scale,
    USE_L2NORM: tl.constexpr,
    HAS_INIT_STATE: tl.constexpr,
    OUTPUT_FINAL_STATE: tl.constexpr,
    K_DIM: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)
    b = pid_bh // H_V
    hv = pid_bh % H_V
    hk = hv // H_RATIO

    offs_k = tl.arange(0, K_DIM)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < V_DIM

    if HAS_INIT_STATE:
        s_ptrs = (
            init_state_ptr
            + b * stride_is_b
            + hv * stride_is_h
            + offs_k[:, None] * stride_is_k
            + offs_v[None, :] * stride_is_v
        )
        S = tl.load(s_ptrs, mask=v_mask[None, :], other=0.0).to(tl.float32)
    else:
        S = tl.zeros((K_DIM, BLOCK_V), dtype=tl.float32)

    q_base = q_ptr + b * stride_q_b + hk * stride_q_h + offs_k * stride_q_k
    k_base = k_ptr + b * stride_k_b + hk * stride_k_h + offs_k * stride_k_k
    v_base = v_ptr + b * stride_v_b + hv * stride_v_h + offs_v * stride_v_v
    g_base = g_ptr + b * stride_g_b + hv * stride_g_h
    beta_base = beta_ptr + b * stride_beta_b + hv * stride_beta_h
    o_base = out_ptr + b * stride_o_b + hv * stride_o_h + offs_v * stride_o_v

    for t in range(L):
        q_t = tl.load(q_base + t * stride_q_l).to(tl.float32)
        k_t = tl.load(k_base + t * stride_k_l).to(tl.float32)
        v_t = tl.load(v_base + t * stride_v_l, mask=v_mask, other=0.0).to(tl.float32)
        g_t = tl.load(g_base + t * stride_g_l).to(tl.float32)
        beta_t = tl.load(beta_base + t * stride_beta_l).to(tl.float32)

        if USE_L2NORM:
            q_t = q_t * tl.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6)
            k_t = k_t * tl.rsqrt(tl.sum(k_t * k_t, axis=0) + 1e-6)

        q_t = q_t * scale
        S = S * tl.exp(g_t)
        kv_mem = tl.sum(S * k_t[:, None], axis=0)
        delta = (v_t - kv_mem) * beta_t
        S = S + k_t[:, None] * delta[None, :]
        o_t = tl.sum(S * q_t[:, None], axis=0)

        tl.store(o_base + t * stride_o_l, o_t.to(out_ptr.dtype.element_ty), mask=v_mask)

    if OUTPUT_FINAL_STATE:
        fs_ptrs = (
            final_state_ptr
            + b * stride_fs_b
            + hv * stride_fs_h
            + offs_k[:, None] * stride_fs_k
            + offs_v[None, :] * stride_fs_v
        )
        tl.store(fs_ptrs, S, mask=v_mask[None, :])


@triton.jit
def _inv_tril_16x16_kernel(
    a_ptr,
    d_ptr,
    stride_a_n,
    stride_a_r,
    stride_a_c,
    stride_d_n,
    stride_d_b,
    stride_d_r,
    stride_d_c,
):
    pid_n = tl.program_id(0)
    pid_b = tl.program_id(1)
    rc = tl.arange(0, 16)
    base_rc = pid_b * 16 + rc

    a_sub = tl.load(
        a_ptr + pid_n * stride_a_n + base_rc[:, None] * stride_a_r + base_rc[None, :] * stride_a_c
    ).to(tl.float32)
    inv = tl.where(rc[:, None] == rc[None, :], 1.0, 0.0)

    for r in tl.static_range(1, 16):
        l_row = tl.sum(tl.where(rc[:, None] == r, a_sub, 0.0), axis=0)
        l_row = tl.where(rc < r, l_row, 0.0)
        contrib = tl.sum(l_row[:, None] * inv, axis=0)
        e_r = (rc == r).to(tl.float32)
        inv = tl.where(rc[:, None] == r, e_r[None, :] - contrib[None, :], inv)

    tl.store(
        d_ptr + pid_n * stride_d_n + pid_b * stride_d_b + rc[:, None] * stride_d_r + rc[None, :] * stride_d_c,
        inv,
    )


def _invert_unit_tril_64(ut_system: torch.Tensor) -> torch.Tensor:
    """Invert ``I + tril(ut_system, -1)`` for ``(..., 64, 64)`` fp32 tensors without rocSOLVER."""
    lead_shape = ut_system.shape[:-2]
    n_mat = ut_system.numel() // (64 * 64)
    if n_mat == 0:
        return torch.empty_like(ut_system)

    A = ut_system.reshape(n_mat, 64, 64).contiguous()
    D = torch.empty((n_mat, 4, 16, 16), device=A.device, dtype=torch.float32)
    _inv_tril_16x16_kernel[(n_mat, 4)](
        A,
        D,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        D.stride(0),
        D.stride(1),
        D.stride(2),
        D.stride(3),
        num_warps=4,
    )

    D0, D1, D2, D3 = D[:, 0], D[:, 1], D[:, 2], D[:, 3]
    A10 = A[:, 16:32, 0:16]
    A20 = A[:, 32:48, 0:16]
    A21 = A[:, 32:48, 16:32]
    A30 = A[:, 48:64, 0:16]
    A31 = A[:, 48:64, 16:32]
    A32 = A[:, 48:64, 32:48]

    M10 = -torch.bmm(D1, torch.bmm(A10, D0))
    M21 = -torch.bmm(D2, torch.bmm(A21, D1))
    M32 = -torch.bmm(D3, torch.bmm(A32, D2))
    M20 = -torch.bmm(D2, torch.bmm(A20, D0) + torch.bmm(A21, M10))
    M31 = -torch.bmm(D3, torch.bmm(A31, D1) + torch.bmm(A32, M21))
    M30 = -torch.bmm(D3, torch.bmm(A30, D0) + torch.bmm(A31, M10) + torch.bmm(A32, M20))

    inv = torch.zeros((n_mat, 64, 64), device=A.device, dtype=torch.float32)
    inv[:, 0:16, 0:16] = D0
    inv[:, 16:32, 0:16] = M10
    inv[:, 16:32, 16:32] = D1
    inv[:, 32:48, 0:16] = M20
    inv[:, 32:48, 16:32] = M21
    inv[:, 32:48, 32:48] = D2
    inv[:, 48:64, 0:16] = M30
    inv[:, 48:64, 16:32] = M31
    inv[:, 48:64, 32:48] = M32
    inv[:, 48:64, 48:64] = D3
    return inv.reshape(*lead_shape, 64, 64)


@triton.jit
def _chunk_state_scan_kernel(
    q_ptr,
    k_ptr,
    kc_ptr,
    nv_ptr,
    ia_ptr,
    cd_ptr,
    init_state_ptr,
    out_ptr,
    final_state_ptr,
    num_chunks,
    V_DIM,
    stride_q_bh,
    stride_q_c,
    stride_q_t,
    stride_q_k,
    stride_k_bh,
    stride_k_c,
    stride_k_t,
    stride_k_k,
    stride_kc_bh,
    stride_kc_c,
    stride_kc_t,
    stride_kc_k,
    stride_nv_bh,
    stride_nv_c,
    stride_nv_t,
    stride_nv_v,
    stride_ia_bh,
    stride_ia_c,
    stride_ia_r,
    stride_ia_t,
    stride_cd_bh,
    stride_cd_c,
    stride_is_bh,
    stride_is_k,
    stride_is_v,
    stride_o_bh,
    stride_o_c,
    stride_o_t,
    stride_o_v,
    stride_fs_bh,
    stride_fs_k,
    stride_fs_v,
    HAS_INIT_STATE: tl.constexpr,
    OUTPUT_FINAL_STATE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    K_DIM: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    offs_c = tl.arange(0, BLOCK_C)
    offs_k = tl.arange(0, K_DIM)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = offs_v < V_DIM

    if HAS_INIT_STATE:
        S = tl.load(
            init_state_ptr + pid_bh * stride_is_bh + offs_k[:, None] * stride_is_k + offs_v[None, :] * stride_is_v,
            mask=v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
    else:
        S = tl.zeros((K_DIM, BLOCK_V), dtype=tl.float32)

    q_bh = q_ptr + pid_bh * stride_q_bh
    k_bh = k_ptr + pid_bh * stride_k_bh
    kc_bh = kc_ptr + pid_bh * stride_kc_bh
    nv_bh = nv_ptr + pid_bh * stride_nv_bh
    ia_bh = ia_ptr + pid_bh * stride_ia_bh
    cd_bh = cd_ptr + pid_bh * stride_cd_bh
    o_bh = out_ptr + pid_bh * stride_o_bh

    for c in range(num_chunks):
        nv_c = tl.load(
            nv_bh + c * stride_nv_c + offs_c[:, None] * stride_nv_t + offs_v[None, :] * stride_nv_v,
            mask=v_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        kc_c = tl.load(
            kc_bh + c * stride_kc_c + offs_c[:, None] * stride_kc_t + offs_k[None, :] * stride_kc_k,
        ).to(tl.float32)
        v_new = nv_c - tl.dot(kc_c, S, input_precision="ieee")

        q_c = tl.load(
            q_bh + c * stride_q_c + offs_c[:, None] * stride_q_t + offs_k[None, :] * stride_q_k,
        ).to(tl.float32)
        ia_c = tl.load(
            ia_bh + c * stride_ia_c + offs_c[:, None] * stride_ia_r + offs_c[None, :] * stride_ia_t,
        ).to(tl.float32)
        out_c = tl.dot(q_c, S, input_precision="ieee") + tl.dot(ia_c, v_new, input_precision="ieee")
        tl.store(
            o_bh + c * stride_o_c + offs_c[:, None] * stride_o_t + offs_v[None, :] * stride_o_v,
            out_c,
            mask=v_mask[None, :],
        )

        k_c_t = tl.load(
            k_bh + c * stride_k_c + offs_c[None, :] * stride_k_t + offs_k[:, None] * stride_k_k,
        ).to(tl.float32)
        c_dec = tl.load(cd_bh + c * stride_cd_c).to(tl.float32)
        S = S * c_dec + tl.dot(k_c_t, v_new, input_precision="ieee")

    if OUTPUT_FINAL_STATE:
        tl.store(
            final_state_ptr + pid_bh * stride_fs_bh + offs_k[:, None] * stride_fs_k + offs_v[None, :] * stride_fs_v,
            S,
            mask=v_mask[None, :],
        )


def triton_causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs,
) -> torch.Tensor:
    k_size = int(weight.shape[-1])
    if (
        not _AUTOROUND_FUSED_OPS
        or not hidden_states.is_cuda
        or hidden_states.requires_grad
        or k_size > 8
        or activation not in (None, "silu")
    ):
        return _ORIG_FUNCS["causal_conv1d_fn"](hidden_states, weight, bias=bias, activation=activation, **kwargs)

    x = hidden_states.contiguous()
    w = weight.contiguous()
    b, d, seq_len = x.shape
    out = torch.empty_like(x)
    x_2d = x.view(b * d, seq_len)
    out_2d = out.view(b * d, seq_len)
    has_bias = bias is not None
    b_arg = bias.contiguous() if has_bias else x_2d

    block_l = 128
    grid = (b * d, triton.cdiv(seq_len, block_l))
    _causal_conv1d_fwd_kernel[grid](
        x_2d,
        w,
        b_arg,
        out_2d,
        b * d,
        d,
        seq_len,
        x_2d.stride(0),
        x_2d.stride(1),
        w.stride(0),
        w.stride(1),
        out_2d.stride(0),
        out_2d.stride(1),
        HAS_BIAS=has_bias,
        APPLY_SILU=(activation == "silu"),
        K_SIZE=k_size,
        BLOCK_L=block_l,
        num_warps=4,
    )
    return out


def triton_causal_conv1d_update(
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    b, d, seq_len = hidden_states.shape
    s_len = int(conv_state.shape[-1])
    k_size = int(weight.shape[-1])
    if (
        not _AUTOROUND_FUSED_OPS
        or not hidden_states.is_cuda
        or hidden_states.requires_grad
        or seq_len != 1
        or s_len < k_size
        or k_size > 8
        or activation not in (None, "silu")
        or not conv_state.is_contiguous()
    ):
        return _ORIG_FUNCS["causal_conv1d_update"](hidden_states, conv_state, weight, bias=bias, activation=activation)

    x = hidden_states.contiguous()
    w = weight.contiguous()
    out = torch.empty_like(x)
    x_1d = x.view(b * d)
    out_1d = out.view(b * d)
    state_2d = conv_state.view(b * d, s_len)
    has_bias = bias is not None
    b_arg = bias.contiguous() if has_bias else x_1d

    block_d = 128
    grid = (triton.cdiv(b * d, block_d),)
    _causal_conv1d_update_kernel[grid](
        x_1d,
        state_2d,
        w,
        b_arg,
        out_1d,
        b * d,
        d,
        s_len,
        x_1d.stride(0),
        state_2d.stride(0),
        state_2d.stride(1),
        w.stride(0),
        w.stride(1),
        out_1d.stride(0),
        HAS_BIAS=has_bias,
        APPLY_SILU=(activation == "silu"),
        K_SIZE=k_size,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


def triton_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_len, num_k_heads, k_head_dim = key.shape
    num_v_heads, v_head_dim = int(value.shape[-2]), int(value.shape[-1])
    if (
        not _AUTOROUND_FUSED_OPS
        or not query.is_cuda
        or query.requires_grad
        or k_head_dim not in (16, 32, 64, 128)
        or num_v_heads % num_k_heads != 0
    ):
        return _ORIG_FUNCS["recurrent_gdn"](
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    g_c = g.contiguous()
    beta_c = beta.contiguous()
    out = torch.empty_like(v)

    has_init = initial_state is not None
    if has_init:
        init_s = initial_state.to(device=v.device, dtype=torch.float32).contiguous()
    else:
        init_s = out  # dummy non-null pointer

    if output_final_state:
        final_s = torch.empty((batch_size, num_v_heads, k_head_dim, v_head_dim), device=v.device, dtype=torch.float32)
    else:
        final_s = out  # dummy non-null pointer

    block_v = 32
    h_ratio = num_v_heads // num_k_heads
    grid = (batch_size * num_v_heads, triton.cdiv(v_head_dim, block_v))
    _recurrent_gdn_kernel[grid](
        q,
        k,
        v,
        g_c,
        beta_c,
        init_s,
        out,
        final_s,
        batch_size,
        seq_len,
        num_v_heads,
        h_ratio,
        v_head_dim,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        g_c.stride(0),
        g_c.stride(1),
        g_c.stride(2),
        beta_c.stride(0),
        beta_c.stride(1),
        beta_c.stride(2),
        init_s.stride(0) if has_init else 0,
        init_s.stride(1) if has_init else 0,
        init_s.stride(2) if has_init else 0,
        init_s.stride(3) if has_init else 0,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        final_s.stride(0) if output_final_state else 0,
        final_s.stride(1) if output_final_state else 0,
        final_s.stride(2) if output_final_state else 0,
        final_s.stride(3) if output_final_state else 0,
        float(k_head_dim ** -0.5),
        USE_L2NORM=bool(use_qk_l2norm_in_kernel),
        HAS_INIT_STATE=has_init,
        OUTPUT_FINAL_STATE=bool(output_final_state),
        K_DIM=k_head_dim,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return out, (final_s if output_final_state else None)


def triton_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, seq_len, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = int(value.shape[-2]), int(value.shape[-1])
    if (
        not _AUTOROUND_FUSED_OPS
        or not query.is_cuda
        or query.requires_grad
        or chunk_size != 64
        or k_head_dim not in (16, 32, 64, 128)
        or seq_len == 0
    ):
        return _ORIG_FUNCS["chunk_gdn"](
            query,
            key,
            value,
            g=g,
            beta=beta,
            chunk_size=chunk_size,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    if seq_len <= 32:
        return triton_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **kwargs,
        )

    initial_dtype = query.dtype
    q, k, v, beta_f, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    if use_qk_l2norm_in_kernel:
        q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    q = q * (k_head_dim ** -0.5)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q = torch.nn.functional.pad(q, (0, 0, 0, pad_size))
        k = torch.nn.functional.pad(k, (0, 0, 0, pad_size))
        v = torch.nn.functional.pad(v, (0, 0, 0, pad_size))
        beta_f = torch.nn.functional.pad(beta_f, (0, pad_size))
        decay = torch.nn.functional.pad(decay, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size
    bh = batch_size * num_v_heads

    v_beta = v * beta_f.unsqueeze(-1)
    k_beta = k * beta_f.unsqueeze(-1)

    q, k, k_beta, v_beta = [
        x.reshape(bh, num_chunks, chunk_size, x.shape[-1]) for x in (q, k, k_beta, v_beta)
    ]
    decay = decay.reshape(bh, num_chunks, chunk_size)

    strictly_upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q.device).triu(1)
    cum_decay = decay.cumsum(dim=-1)
    pairwise_decay = (cum_decay.unsqueeze(-1) - cum_decay.unsqueeze(-2)).masked_fill(strictly_upper, float("-inf")).exp()

    ut_system = (k_beta @ k.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = ((q @ k.transpose(-1, -2)) * pairwise_decay).contiguous()
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)

    ut_inv = _invert_unit_tril_64(ut_system)
    new_values = (ut_inv @ v_beta).contiguous()
    k_cumdecay = (ut_inv @ decayed_k_beta).contiguous()

    q_dec = (q * cum_decay.exp().unsqueeze(-1)).contiguous()
    k_dec = (k * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)).contiguous()
    chunk_decay = cum_decay[..., -1].exp().contiguous()

    core_attn_out = torch.empty((bh, num_chunks, chunk_size, v_head_dim), device=q.device, dtype=torch.float32)
    has_init = initial_state is not None
    init_s = initial_state.reshape(bh, k_head_dim, v_head_dim).to(device=q.device, dtype=torch.float32).contiguous() if has_init else core_attn_out
    final_s = torch.empty((bh, k_head_dim, v_head_dim), device=q.device, dtype=torch.float32) if output_final_state else core_attn_out

    block_v = 16
    grid = (bh, triton.cdiv(v_head_dim, block_v))
    _chunk_state_scan_kernel[grid](
        q_dec,
        k_dec,
        k_cumdecay,
        new_values,
        intra_chunk_attn,
        chunk_decay,
        init_s,
        core_attn_out,
        final_s,
        num_chunks,
        v_head_dim,
        q_dec.stride(0),
        q_dec.stride(1),
        q_dec.stride(2),
        q_dec.stride(3),
        k_dec.stride(0),
        k_dec.stride(1),
        k_dec.stride(2),
        k_dec.stride(3),
        k_cumdecay.stride(0),
        k_cumdecay.stride(1),
        k_cumdecay.stride(2),
        k_cumdecay.stride(3),
        new_values.stride(0),
        new_values.stride(1),
        new_values.stride(2),
        new_values.stride(3),
        intra_chunk_attn.stride(0),
        intra_chunk_attn.stride(1),
        intra_chunk_attn.stride(2),
        intra_chunk_attn.stride(3),
        chunk_decay.stride(0),
        chunk_decay.stride(1),
        init_s.stride(0) if has_init else 0,
        init_s.stride(1) if has_init else 0,
        init_s.stride(2) if has_init else 0,
        core_attn_out.stride(0),
        core_attn_out.stride(1),
        core_attn_out.stride(2),
        core_attn_out.stride(3),
        final_s.stride(0) if output_final_state else 0,
        final_s.stride(1) if output_final_state else 0,
        final_s.stride(2) if output_final_state else 0,
        HAS_INIT_STATE=has_init,
        OUTPUT_FINAL_STATE=bool(output_final_state),
        BLOCK_C=chunk_size,
        K_DIM=k_head_dim,
        BLOCK_V=block_v,
        num_warps=4,
        num_stages=1,
    )

    out = core_attn_out.reshape(batch_size, num_v_heads, total_len, v_head_dim)[:, :, :seq_len]
    out = out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    last_state = final_s.reshape(batch_size, num_v_heads, k_head_dim, v_head_dim) if output_final_state else None
    return out, last_state


@triton.jit
def _rms_norm_gated_fwd_kernel(
    x_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    D,
    stride_xm,
    stride_gm,
    stride_om,
    eps,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D

    xf = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    gf = tl.load(gate_ptr + row * stride_gm + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0)

    inv_rms = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
    normed = (xf * inv_rms).to(out_ptr.dtype.element_ty) * w
    gated = normed.to(tl.float32) * (gf * tl.sigmoid(gf))
    tl.store(out_ptr + row * stride_om + offs, gated.to(out_ptr.dtype.element_ty), mask=mask)


def triton_rms_norm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused RMSNorm + SiLU-gated elementwise multiply for ``Qwen3_5RMSNormGated``."""
    D = hidden_states.shape[-1]
    if not hidden_states.is_cuda or D > 2048:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        y = weight * x.to(input_dtype)
        return (y * torch.nn.functional.silu(gate.float())).to(input_dtype)

    x_2d = hidden_states.reshape(-1, D).contiguous()
    g_2d = gate.reshape(-1, D).contiguous()
    M = x_2d.shape[0]
    out = torch.empty_like(x_2d)
    if M == 0:
        return out.reshape_as(hidden_states)

    w = weight if weight.device == x_2d.device else weight.to(x_2d.device)
    if w.dtype != out.dtype:
        w = w.to(out.dtype)
    block_d = max(64, triton.next_power_of_2(D))
    num_warps = 4 if block_d <= 1024 else 8
    _rms_norm_gated_fwd_kernel[(M,)](
        x_2d,
        g_2d,
        w.contiguous(),
        out,
        D,
        x_2d.stride(0),
        g_2d.stride(0),
        out.stride(0),
        float(eps),
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out.reshape_as(hidden_states)


@triton.jit
def _swiglu_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < n_elements
    gf = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    uf = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = gf * tl.sigmoid(gf) * uf
    tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused ``silu(gate) * up`` Triton kernel for ``Qwen3_5MLP``."""
    if not gate.is_cuda:
        return torch.nn.functional.silu(gate) * up
    g = gate.contiguous()
    u = up.contiguous()
    n_elements = g.numel()
    out = torch.empty_like(g)
    if n_elements == 0:
        return out
    block_size = 1024
    _swiglu_fwd_kernel[(triton.cdiv(n_elements, block_size),)](
        g, u, out, n_elements, BLOCK_SIZE=block_size, num_warps=4,
    )
    return out


def install_qwen35_triton_hooks() -> bool:
    """Install Triton Qwen3.5 GatedDeltaNet + CausalConv1d + NormGated + SwiGLU kernels."""
    global _HOOKED
    if _HOOKED or not _AUTOROUND_FUSED_OPS:
        return _HOOKED
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
    except Exception:
        return False

    if "causal_conv1d_fn" not in _ORIG_FUNCS:
        _ORIG_FUNCS["causal_conv1d_fn"] = q35.causal_conv1d_fn
        _ORIG_FUNCS["causal_conv1d_update"] = q35.causal_conv1d_update
        _ORIG_FUNCS["recurrent_gdn"] = q35.torch_recurrent_gated_delta_rule
        _ORIG_FUNCS["chunk_gdn"] = q35.torch_chunk_gated_delta_rule
        _ORIG_FUNCS["rms_norm_gated_fwd"] = q35.Qwen3_5RMSNormGated.forward
        _ORIG_FUNCS["mlp_fwd"] = q35.Qwen3_5MLP.forward

    q35.causal_conv1d_fn = triton_causal_conv1d_fn
    q35.causal_conv1d_update = triton_causal_conv1d_update
    q35.torch_recurrent_gated_delta_rule = triton_recurrent_gated_delta_rule
    q35.torch_chunk_gated_delta_rule = triton_chunk_gated_delta_rule

    orig_norm_gated = _ORIG_FUNCS["rms_norm_gated_fwd"]
    orig_mlp_fwd = _ORIG_FUNCS["mlp_fwd"]

    def _fused_rms_norm_gated_fwd(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if (
            _AUTOROUND_FUSED_OPS
            and not torch.is_grad_enabled()
            and hidden_states.is_cuda
            and getattr(self, "activation", "silu") == "silu"
            and hidden_states.shape[-1] <= 2048
        ):
            return triton_rms_norm_gated(hidden_states, gate, self.weight, self.variance_epsilon)
        return orig_norm_gated(self, hidden_states, gate)

    def _fused_qwen35_mlp_fwd(self, x: torch.Tensor) -> torch.Tensor:
        if (
            _AUTOROUND_FUSED_OPS
            and not torch.is_grad_enabled()
            and x.is_cuda
            and getattr(self.config, "hidden_act", "silu") == "silu"
        ):
            return self.down_proj(triton_swiglu(self.gate_proj(x), self.up_proj(x)))
        return orig_mlp_fwd(self, x)

    q35.Qwen3_5RMSNormGated.forward = _fused_rms_norm_gated_fwd
    q35.Qwen3_5MLP.forward = _fused_qwen35_mlp_fwd
    _HOOKED = True
    return True
